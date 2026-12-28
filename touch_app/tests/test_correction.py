"""Unit tests for Wasel AI Phase 3 ArabicContextReranker (Baseline)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from candidate_generation import ArabicCandidateGenerator
from correction import ArabicContextReranker


class TestContextReranker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        vocab_path = APP_DIR / "vocab_registry.json"
        cls.gen = ArabicCandidateGenerator.from_json(vocab_path)
        cls.reranker = ArabicContextReranker(cls.gen)

    def test_01_valid_word_protected_from_false_correction(self):
        # Even with context, a valid closed-vocab expression must remain unchanged.
        res = self.reranker.rerank("ماء", context_text="أريد", k=3)
        self.assertEqual(res["corrected_text"], "ماء")
        self.assertFalse(res["auto_corrected"])
        self.assertEqual(res["reason"], "already_valid_surface")

    def test_02_context_boosts_food_or_drink_after_want(self):
        res_no_ctx = self.reranker.rerank("ماأ", context_text="", k=3)
        res_ctx = self.reranker.rerank("ماأ", context_text="أريد", k=3)
        score_no_ctx = next(c["score"] for c in res_no_ctx["candidates"] if c["text"] == "ماء")
        score_ctx = next(c["score"] for c in res_ctx["candidates"] if c["text"] == "ماء")
        self.assertGreater(score_ctx, score_no_ctx)
        self.assertEqual(res_ctx["candidates"][0]["text"], "ماء")

    def test_03_yemeni_context_boosts_appropriate_word(self):
        res = self.reranker.rerank("مساعده", context_text="أشتي", k=3)
        self.assertEqual(res["candidates"][0]["text"], "مساعدة")
        self.assertGreater(res["candidates"][0]["context_bonus"], 0.0)
        self.assertTrue(res["auto_corrected"])
        self.assertEqual(res["corrected_text"], "مساعدة")

    def test_04_low_confidence_abstains_and_preserves_input(self):
        res = self.reranker.rerank("zzzzqqqq", context_text="أريد", k=3)
        self.assertTrue(res["abstained"])
        self.assertFalse(res["auto_corrected"])
        self.assertEqual(res["corrected_text"], "zzzzqqqq")

    def test_05_zero_context_empty_query(self):
        res = self.reranker.rerank("   ", context_text="أنا", k=3)
        self.assertTrue(res["abstained"])
        self.assertEqual(res["candidates"], [])
        self.assertEqual(res["reason"], "empty_query")


if __name__ == "__main__":
    unittest.main(verbosity=2)
