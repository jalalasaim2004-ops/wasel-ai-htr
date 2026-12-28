"""Wasel AI Phase 3 — Lightweight Contextual Arabic Reranker (Baseline).

Pure Python Standard Library implementation providing:
  - Context-aware reranking of Phase 2 Top-K candidates using:
      1. Candidate generation score (confusion-weighted edit distance + bigram sim)
      2. Lexical & category transition priors (prev_word -> next candidate)
      3. Dialect consistency preference (MSA <-> MSA, Yemeni <-> Yemeni)
      4. Valid-word protection (avoids altering already-valid closed-vocab words)
  - Explicit Abstention when confidence is low (minimizes False Correction Rate)
  - Strict preservation of original Arabic surface text
  - Zero-retraining compatibility with dynamically expanded vocabularies
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple

from candidate_generation import ArabicCandidateGenerator, make_lookup_key, preserve_surface

# Lightweight, transparent Arabic phrase & category transition priors.
# Key: lookup_key(previous_word) -> {next_category: bonus}
CATEGORY_TRANSITIONS: Dict[str, Dict[str, float]] = {
    "اريد": {"food_and_drinks": 0.14, "health_and_emergencies": 0.14, "requests": 0.08, "education": 0.06},
    "اشتي": {"food_and_drinks": 0.14, "health_and_emergencies": 0.14, "requests": 0.08, "education": 0.06},
    "ما": {"requests": 0.10, "daily_communication": 0.08},
    "لا": {"requests": 0.12, "daily_communication": 0.08},
    "اين": {"transportation": 0.14, "health_and_emergencies": 0.12, "family": 0.08, "education": 0.08},
    "فين": {"transportation": 0.14, "health_and_emergencies": 0.12, "family": 0.08, "education": 0.08},
    "انا": {"emotions": 0.14, "health_and_emergencies": 0.12, "food_and_drinks": 0.10},
    "اتصل": {"family": 0.14, "health_and_emergencies": 0.14},
    "السلام": {"common_social_expressions": 0.12},
}

# Explicit high-precision word bigram priors (lookup_key(prev), lookup_key(cand)) -> bonus
EXACT_BIGRAMS: Dict[Tuple[str, str], float] = {
    ("اريد", "ماء"): 0.10,
    ("اريد", "مساعده"): 0.10,
    ("اريد", "دواء"): 0.10,
    ("اريد", "طبيب"): 0.10,
    ("اشتي", "ماء"): 0.10,
    ("اشتي", "مساعده"): 0.10,
    ("اشتي", "دواء"): 0.10,
    ("اشتي", "طبيب"): 0.10,
    ("انا", "عطشان"): 0.12,
    ("انا", "تعبان"): 0.12,
    ("انا", "سعيد"): 0.10,
    ("انا", "حزين"): 0.10,
    ("انا", "خائف"): 0.10,
    ("انا", "قلق"): 0.10,
    ("انا", "مرتاح"): 0.10,
    ("اين", "البيت"): 0.12,
    ("اين", "مستشفي"): 0.12,
    ("اين", "امي"): 0.10,
    ("فين", "البيت"): 0.12,
    ("فين", "مستشفي"): 0.12,
    ("فين", "امي"): 0.10,
}


class ArabicContextReranker:
    """Reranks Phase 2 Top-K candidates using sentence context with safe Abstention."""

    def __init__(
        self,
        generator: ArabicCandidateGenerator,
        abstain_threshold: float = 0.55,
        auto_correct_threshold: float = 0.70,
        pool_k: int = 8,
    ) -> None:
        self.generator = generator
        self.abstain_threshold = abstain_threshold
        self.auto_correct_threshold = auto_correct_threshold
        self.pool_k = max(3, pool_k)

    def _dialect_of_prev(self, prev_key: str) -> Optional[str]:
        if not prev_key:
            return None
        for idx, k in enumerate(self.generator.keys):
            if k == prev_key:
                return str(self.generator.entries[idx]["dialect"])
        return None

    def _exact_surface_set(self) -> Set[str]:
        return {str(e["expression"]) for e in self.generator.entries}

    def rerank(
        self,
        raw_text: str,
        context_text: str = "",
        k: int = 3,
    ) -> Dict[str, object]:
        query = preserve_surface(raw_text)
        if not query:
            return {
                "query": "",
                "context": preserve_surface(context_text),
                "candidates": [],
                "corrected_text": "",
                "auto_corrected": False,
                "abstained": True,
                "reason": "empty_query",
            }

        k = max(1, min(int(k), 10))
        ctx_clean = preserve_surface(context_text)
        prev_tokens = ctx_clean.split() if ctx_clean else []
        prev_key = make_lookup_key(prev_tokens[-1]) if prev_tokens else ""
        prev_dialect = self._dialect_of_prev(prev_key)

        phase2 = self.generator.generate(query, k=max(self.pool_k, k))
        pool = phase2["candidates"]
        if not pool:
            return {
                "query": query,
                "context": ctx_clean,
                "candidates": [],
                "corrected_text": query,
                "auto_corrected": False,
                "abstained": True,
                "reason": "no_candidates",
            }

        exact_surfaces = self._exact_surface_set()
        input_already_valid = query in exact_surfaces

        reranked: List[Dict[str, object]] = []
        for cand in pool:
            base_score = float(cand["score"])
            cand_text = str(cand["text"])
            cand_key = make_lookup_key(cand_text)
            cand_cat = str(cand.get("category", "general"))
            cand_dial = str(cand.get("dialect", "MSA"))

            context_bonus = 0.0
            if prev_key:
                context_bonus += CATEGORY_TRANSITIONS.get(prev_key, {}).get(cand_cat, 0.0)
                context_bonus += EXACT_BIGRAMS.get((prev_key, cand_key), 0.0)
                if prev_dialect and cand_dial == prev_dialect:
                    context_bonus += 0.03

            # Protect already-valid words from being erroneously rewritten by weak context
            valid_self_bonus = 0.10 if (input_already_valid and cand_text == query) else 0.0

            final_score = round(min(1.0, base_score + context_bonus + valid_self_bonus), 4)
            reranked.append({
                "text": cand_text,  # ALWAYS original Arabic surface
                "dialect": cand_dial,
                "category": cand_cat,
                "distance": cand["distance"],
                "base_score": base_score,
                "context_bonus": round(context_bonus, 4),
                "score": final_score,
                "verified_by_native": cand.get("verified_by_native", True),
            })

        reranked.sort(key=lambda item: (-float(item["score"]), float(item["distance"]), str(item["text"])))
        top_k = reranked[:k]
        top_cand = top_k[0]
        top_score = float(top_cand["score"])

        abstained = top_score < self.abstain_threshold
        if input_already_valid:
            corrected_text = query
            auto_corrected = False
            reason = "already_valid_surface"
        elif abstained:
            corrected_text = query
            auto_corrected = False
            reason = "low_confidence_abstain"
        elif top_score >= self.auto_correct_threshold and top_cand["text"] != query:
            corrected_text = str(top_cand["text"])
            auto_corrected = True
            reason = "confident_contextual_correction"
        else:
            corrected_text = query
            auto_corrected = False
            reason = "suggest_only_needs_user_confirm"

        return {
            "query": query,
            "context": ctx_clean,
            "prev_word": prev_tokens[-1] if prev_tokens else "",
            "candidates": top_k,
            "corrected_text": corrected_text,
            "auto_corrected": auto_corrected,
            "abstained": abstained,
            "reason": reason,
        }
