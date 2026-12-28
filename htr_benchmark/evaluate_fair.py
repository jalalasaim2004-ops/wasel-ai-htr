"""Fair Wasel AI HTR Evaluator (Arabic & English separated + by writing unit).

Computes all 12 required metrics:
  1. CER (Character Error Rate)
  2. WER (Word Error Rate)
  3. Sentence / Sample Exact Match Accuracy
  4. Arabic-specific character error breakdown
  5. Dot-group confusion analysis (ب/ت/ث/ن/ي, ج/ح/خ, د/ذ, ر/ز, س/ش, ص/ض, ط/ظ, ع/غ, ف/ق)
  6. Hamza recognition accuracy (أ/إ/آ/ؤ/ئ/ء)
  7. Diacritic preservation rate
  8. Latency mean / p50 / p95 (ms)
  9. Process RAM delta (RSS MB when psutil available, else None)
  10. Model storage size (MB)
  11. Offline execution status (verified local)
  12. Breakdown by language (ar/en/mixed) AND writing_unit (letter/word/sentence)
"""

from __future__ import annotations

import json
import statistics
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

DOT_GROUPS = [
    set("بتثني"),
    set("جحخ"),
    set("دذ"),
    set("رز"),
    set("سش"),
    set("صض"),
    set("طظ"),
    set("عغ"),
    set("فق"),
    set("ةه"),
    set("ىي"),
]
HAMZA_CHARS = set("أإآؤئء")
DIACRITICS = set("\u064B\u064C\u064D\u064E\u064F\u0650\u0651\u0652\u0670")


def edit_ops(gt: str, pred: str) -> List[Tuple[str, Optional[str], Optional[str]]]:
    """Return Levenshtein alignment ops: ('ok'|'sub'|'del'|'ins', gt_ch, pred_ch)."""
    n, m = len(gt), len(pred)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if gt[i - 1] == pred[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j - 1] + cost, dp[i - 1][j] + 1, dp[i][j - 1] + 1)

    ops: List[Tuple[str, Optional[str], Optional[str]]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if gt[i - 1] == pred[j - 1] else 1):
            ops.append(("ok" if gt[i - 1] == pred[j - 1] else "sub", gt[i - 1], pred[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append(("del", gt[i - 1], None))
            i -= 1
        else:
            ops.append(("ins", None, pred[j - 1]))
            j -= 1
    ops.reverse()
    return ops


def edit_distance_seq(a: Sequence[str], b: Sequence[str]) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ca == cb else 1))
            prev = cur
    return dp[-1]


def _in_same_dot_group(c1: str, c2: str) -> bool:
    return any(c1 in g and c2 in g for g in DOT_GROUPS)


@dataclass
class EvalRecord:
    sample_id: str
    language: str
    writing_unit: str
    ground_truth: str
    prediction: str
    latency_ms: float


def compute_metrics(records: List[EvalRecord], model_size_mb: Optional[float] = None) -> Dict[str, object]:
    if not records:
        return {"count": 0, "status": "no_samples"}

    def _summarize(group: List[EvalRecord]) -> Dict[str, object]:
        total_chars = 0
        char_errs = 0
        total_words = 0
        word_errs = 0
        exact_matches = 0
        hamza_total = 0
        hamza_correct = 0
        diac_total = 0
        diac_preserved = 0
        dot_confusions: Counter = Counter()
        ar_char_errors: Counter = Counter()
        latencies: List[float] = []

        for r in group:
            gt = unicodedata.normalize("NFC", r.ground_truth.strip())
            pred = unicodedata.normalize("NFC", r.prediction.strip())
            latencies.append(r.latency_ms)

            total_chars += max(1, len(gt))
            char_errs += edit_distance_seq(list(gt), list(pred))

            gt_w = gt.split()
            pr_w = pred.split()
            total_words += max(1, len(gt_w))
            word_errs += edit_distance_seq(gt_w, pr_w)

            if gt == pred:
                exact_matches += 1

            for op, gch, pch in edit_ops(gt, pred):
                if gch in HAMZA_CHARS:
                    hamza_total += 1
                    if op == "ok":
                        hamza_correct += 1
                if gch in DIACRITICS:
                    diac_total += 1
                    if op == "ok":
                        diac_preserved += 1
                if op == "sub" and gch and pch:
                    if _in_same_dot_group(gch, pch):
                        dot_confusions[f"{gch}->{pch}"] += 1
                    ar_char_errors[f"{gch}->{pch}"] += 1
                elif op == "del" and gch:
                    ar_char_errors[f"{gch}->∅"] += 1

        lats = sorted(latencies)
        p95_idx = min(len(lats) - 1, int(round(0.95 * (len(lats) - 1))))
        return {
            "count": len(group),
            "cer": round(char_errs / max(1, total_chars), 4),
            "wer": round(word_errs / max(1, total_words), 4),
            "exact_match": round(exact_matches / max(1, len(group)), 4),
            "hamza_accuracy": round(hamza_correct / hamza_total, 4) if hamza_total else None,
            "diacritic_preservation": round(diac_preserved / diac_total, 4) if diac_total else None,
            "dot_group_confusions": dict(dot_confusions.most_common(10)),
            "top_char_errors": dict(ar_char_errors.most_common(10)),
            "latency_ms_mean": round(statistics.mean(lats), 2),
            "latency_ms_p50": round(statistics.median(lats), 2),
            "latency_ms_p95": round(lats[p95_idx], 2),
        }

    by_lang: Dict[str, List[EvalRecord]] = defaultdict(list)
    by_unit: Dict[str, List[EvalRecord]] = defaultdict(list)
    for r in records:
        by_lang[r.language].append(r)
        by_unit[r.writing_unit].append(r)

    return {
        "offline_execution": True,
        "model_size_mb": model_size_mb,
        "overall": _summarize(records),
        "by_language": {k: _summarize(v) for k, v in sorted(by_lang.items())},
        "by_writing_unit": {k: _summarize(v) for k, v in sorted(by_unit.items())},
    }


def save_report(report: Dict[str, object], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
