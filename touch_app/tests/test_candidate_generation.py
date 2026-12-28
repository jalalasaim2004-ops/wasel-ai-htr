"""Unit tests for Wasel AI Phase 2 ArabicCandidateGenerator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from candidate_generation import (
    ArabicCandidateGenerator,
    VocabTrie,
    confusion_weighted_edit_distance,
    make_lookup_key,
    preserve_surface,
)


class TestCandidateGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        vocab_path = APP_DIR / "vocab_registry.json"
        if vocab_path.exists():
            cls.gen = ArabicCandidateGenerator.from_json(vocab_path)
        else:
            cls.gen = ArabicCandidateGenerator(entries=[
                {"expression": "أشتي", "dialect": "Yemeni", "category": "requests", "priority": 1.5, "verified_by_native": False},
                {"expression": "مساعدة", "dialect": "MSA", "category": "requests", "priority": 1.5, "verified_by_native": True},
                {"expression": "تعبان", "dialect": "Yemeni", "category": "health_and_emergencies", "priority": 1.5, "verified_by_native": False},
                {"expression": "مستشفى", "dialect": "MSA", "category": "health_and_emergencies", "priority": 1.5, "verified_by_native": True},
                {"expression": "طعام", "dialect": "MSA", "category": "food_and_drinks", "priority": 1.4, "verified_by_native": True},
                {"expression": "طبيب", "dialect": "MSA", "category": "health_and_emergencies", "priority": 1.4, "verified_by_native": True},
            ])

    def test_01_trie_exact_and_prefix(self):
        trie = VocabTrie()
        trie.insert(make_lookup_key("مساعدة"), 0)
        trie.insert(make_lookup_key("مستشفى"), 1)
        self.assertEqual(trie.search_exact(make_lookup_key("مساعده")), [0])
        self.assertEqual(set(trie.search_prefix("مس")), {0, 1})

    def test_02_confusion_weighted_distance_prefers_dot_error(self):
        # Dot confusion (ب vs ت) should cost LESS than unrelated substitution (ب vs ك)
        d_dot = confusion_weighted_edit_distance("تعبان", "بعثان")
        d_unrel = confusion_weighted_edit_distance("تعبان", "كعلان")
        self.assertLess(d_dot, d_unrel)

    def test_03_dot_substitution_recovery_top1(self):
        # Simulate Air-Writing dot error: نشتي / أستي -> أشتي
        res = self.gen.generate("استي", k=3)
        self.assertFalse(res["abstained"])
        self.assertEqual(res["candidates"][0]["text"], "أشتي")

    def test_04_transposition_recovery_top1(self):
        # Simulate character transposition: مافشي -> مافيش
        res = self.gen.generate("مافشي", k=3)
        self.assertFalse(res["abstained"])
        self.assertEqual(res["candidates"][0]["text"], "مافيش")

    def test_05_surface_arabic_never_replaced_by_lookup_key(self):
        res = self.gen.generate("مساعده", k=3)
        self.assertEqual(res["candidates"][0]["text"], "مساعدة")
        self.assertNotEqual(res["candidates"][0]["text"], make_lookup_key("مساعدة"))
        # Original input formatting cleaned without losing diacritics
        self.assertEqual(preserve_surface("\u200f أَشتي "), "أَشتي")

    def test_06_low_confidence_abstention(self):
        res = self.gen.generate("zzzzqqqq", k=3)
        self.assertTrue(res["abstained"])

    def test_07_zero_retraining_dynamic_addition(self):
        gen = ArabicCandidateGenerator(entries=[{"expression": "سلام", "dialect": "MSA"}])
        gen.add_entry({"expression": "أبسر", "dialect": "Yemeni", "verified_by_native": False})
        res = gen.generate("ابسر", k=2)
        self.assertEqual(res["candidates"][0]["text"], "أبسر")
        self.assertFalse(res["abstained"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
