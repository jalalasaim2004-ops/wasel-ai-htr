"""Unified Arabic + English + Diacritics + Digits charset for Wasel AI HTR.

Index 0 is ALWAYS reserved for the CTC blank token.
Pure Python (zero heavy dependencies) so it works identically during:
  - PyTorch training (Colab / Windows)
  - ONNX Runtime CPU inference (Windows / Raspberry Pi 4/5)
  - Evaluation & error analysis
"""

from __future__ import annotations

import math
import unicodedata
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

# Full Arabic orthography: letters, hamza variants, ta marbuta, alef maqsura, tatweel
ARABIC_LETTERS = "ءآأؤإئابةتثجحخدذرزسشصضطظعغـفقكلمنهوىي"
# Optional Arabic diacritics (tanwin, harakat, shadda, sukun, dagger alef)
ARABIC_DIACRITICS = "\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652\u0670"
ARABIC_DIGITS = "٠١٢٣٤٥٦٧٨٩"
ARABIC_PUNCT = "،؛؟"

LATIN_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
ASCII_DIGITS = "0123456789"
COMMON_PUNCT = " .,;:!?()'-/"

WASEL_CHARSET_AR_EN = (
    COMMON_PUNCT
    + ASCII_DIGITS
    + LATIN_LETTERS
    + ARABIC_PUNCT
    + ARABIC_DIGITS
    + ARABIC_LETTERS
    + ARABIC_DIACRITICS
)


def _log_softmax(vec: Sequence[float]) -> List[float]:
    m = max(vec)
    exps = [math.exp(v - m) for v in vec]
    s = math.log(sum(exps))
    return [v - m - s for v in vec]


def _log_add(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a < b:
        a, b = b, a
    return a + math.log1p(math.exp(b - a))


@dataclass
class BeamHypothesis:
    text: str
    score: float
    confidence: float


class WaselCharset:
    def __init__(self, chars: str = WASEL_CHARSET_AR_EN) -> None:
        if len(set(chars)) != len(chars):
            raise ValueError("Charset contains duplicate characters.")
        self.chars = chars
        self._to_id: Dict[str, int] = {c: i + 1 for i, c in enumerate(chars)}

    @property
    def num_classes(self) -> int:
        return len(self.chars) + 1  # + CTC blank at index 0

    def normalize_text(self, text: str, keep_diacritics: bool = True) -> str:
        text = unicodedata.normalize("NFC", text).strip()
        if not keep_diacritics:
            diac = set(ARABIC_DIACRITICS)
            text = "".join(c for c in text if c not in diac)
        return " ".join(text.split())

    def encode(self, text: str, keep_diacritics: bool = True) -> List[int]:
        norm = self.normalize_text(text, keep_diacritics=keep_diacritics)
        return [self._to_id[c] for c in norm if c in self._to_id]

    def decode_greedy(self, token_ids: Sequence[int]) -> str:
        out: List[str] = []
        prev = 0
        for raw_id in token_ids:
            tid = int(raw_id)
            if tid != prev and tid != 0 and 1 <= tid <= len(self.chars):
                out.append(self.chars[tid - 1])
            prev = tid
        return "".join(out)

    def decode_prefix_beam(
        self,
        logits: Sequence[Sequence[float]],
        beam_width: int = 8,
        top_k_chars: int = 6,
        lexicon_scorer: Optional[object] = None,
        alpha: float = 0.0,
    ) -> List[BeamHypothesis]:
        """CTC prefix beam search returning top hypotheses + confidence scores.

        Visual score is always preserved; optional `lexicon_scorer(prefix)` only adds
        `alpha * score` when explicitly requested (default alpha=0.0 keeps pure visual output).
        """
        beams: Dict[str, Tuple[float, float]] = {"": (0.0, -math.inf)}  # (log_p_blank, log_p_nonblank)

        for frame in logits:
            log_probs = _log_softmax(frame)
            ranked = sorted(enumerate(log_probs), key=lambda x: x[1], reverse=True)
            top_indices = {0}
            for idx, _ in ranked[:top_k_chars]:
                top_indices.add(idx)

            next_beams: Dict[str, Tuple[float, float]] = {}
            for prefix, (pb, pnb) in beams.items():
                p_tot = _log_add(pb, pnb)
                for idx in top_indices:
                    lp = log_probs[idx]
                    if idx == 0:
                        nb_pb, nb_pnb = next_beams.get(prefix, (-math.inf, -math.inf))
                        next_beams[prefix] = (_log_add(nb_pb, p_tot + lp), nb_pnb)
                    else:
                        ch = self.chars[idx - 1]
                        new_prefix = prefix + ch
                        end_same = bool(prefix) and prefix[-1] == ch
                        nb_pb, nb_pnb = next_beams.get(new_prefix, (-math.inf, -math.inf))
                        if end_same:
                            # Repeated char requires a blank between occurrences
                            next_beams[new_prefix] = (nb_pb, _log_add(nb_pnb, pb + lp))
                            # Otherwise collapse into the same prefix
                            s_pb, s_pnb = next_beams.get(prefix, (-math.inf, -math.inf))
                            next_beams[prefix] = (s_pb, _log_add(s_pnb, pnb + lp))
                        else:
                            next_beams[new_prefix] = (nb_pb, _log_add(nb_pnb, p_tot + lp))

            # Prune to beam_width
            scored = sorted(
                next_beams.items(),
                key=lambda kv: _log_add(kv[1][0], kv[1][1]),
                reverse=True,
            )[:beam_width]
            beams = dict(scored)

        hyps: List[Tuple[str, float]] = []
        for prefix, (pb, pnb) in beams.items():
            vis_score = _log_add(pb, pnb)
            lm_bonus = 0.0
            if lexicon_scorer is not None and alpha > 0.0 and callable(lexicon_scorer):
                lm_bonus = alpha * float(lexicon_scorer(prefix))
            hyps.append((prefix, vis_score + lm_bonus))

        hyps.sort(key=lambda x: x[1], reverse=True)
        if not hyps:
            return []
        max_s = hyps[0][1]
        exps = [math.exp(max(-50.0, s - max_s)) for _, s in hyps]
        denom = sum(exps) or 1.0
        return [
            BeamHypothesis(text=t, score=round(s, 4), confidence=round(e / denom, 4))
            for (t, s), e in zip(hyps, exps)
        ]
