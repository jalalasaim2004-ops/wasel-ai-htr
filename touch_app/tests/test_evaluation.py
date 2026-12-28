"""Unit tests for Wasel AI Phase 5 Evaluation Suite."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from evaluate import compute_cer, compute_wer, evaluate_predictions, run_ablation


class TestEvaluationSuite(unittest.TestCase):
    def test_01_cer_and_wer_exact(self):
        self.assertEqual(compute_cer("أشتي", "أشتي"), 0.0)
        self.assertEqual(compute_wer("أريد ماء", "أريد ماء"), 0.0)
        self.assertAlmostEqual(compute_cer("مساعدة", "مساعده"), 1 / 6, places=4)
        self.assertAlmostEqual(compute_wer("أريد ماء", "أريد طعام"), 0.5, places=4)

    def test_02_metrics_precision_recall_fcr(self):
        recs = [
            # Valid input kept unchanged
            {"clean_text": "ماء", "noisy_text": "ماء", "pred_text": "ماء", "top3_texts": ["ماء"], "abstained": False, "latency_ms": 1.0},
            # Valid input falsely modified -> contributes to FCR & FP
            {"clean_text": "نعم", "noisy_text": "نعم", "pred_text": "لا", "top3_texts": ["لا"], "abstained": False, "latency_ms": 2.0},
            # Error input correctly fixed -> TP
            {"clean_text": "أشتي", "noisy_text": "استي", "pred_text": "أشتي", "top3_texts": ["أشتي"], "abstained": False, "latency_ms": 3.0},
            # Error input left unfixed -> FN (not FP)
            {"clean_text": "تعبان", "noisy_text": "طعبان", "pred_text": "طعبان", "top3_texts": ["تعبان"], "abstained": True, "latency_ms": 4.0},
        ]
        m = evaluate_predictions(recs)
        self.assertEqual(m["count"], 4)
        self.assertEqual(m["valid_inputs"], 2)
        self.assertEqual(m["error_inputs"], 2)
        self.assertAlmostEqual(m["correction_precision"], 0.5, places=4)
        self.assertAlmostEqual(m["correction_recall"], 0.5, places=4)
        self.assertAlmostEqual(m["false_correction_rate"], 0.5, places=4)
        self.assertAlmostEqual(m["top1_accuracy"], 0.5, places=4)
        self.assertAlmostEqual(m["top3_accuracy"], 0.75, places=4)
        self.assertAlmostEqual(m["abstention_rate"], 0.25, places=4)

    def test_03_ablation_improves_synthetic_samples_with_zero_fcr(self):
        samples = [
            # Valid unchanged samples (25%)
            {"clean_text": "ماء", "noisy_text": "ماء", "context_text": "أريد"},
            {"clean_text": "أشتي", "noisy_text": "أشتي", "context_text": ""},
            # Noisy Air-Writing / OCR errors (75%)
            {"clean_text": "أشتي", "noisy_text": "استي", "context_text": ""},
            {"clean_text": "مافيش", "noisy_text": "مافشي", "context_text": ""},
            {"clean_text": "مساعدة", "noisy_text": "مساعده", "context_text": "أشتي"},
            {"clean_text": "ماء", "noisy_text": "ماأ", "context_text": "أريد"},
            {"clean_text": "تعبان", "noisy_text": "بعثان", "context_text": "أنا"},
            {"clean_text": "طبيب", "noisy_text": "طتيب", "context_text": "أريد"},
        ]
        report = run_ablation(samples, vocab_path=APP_DIR / "vocab_registry.json", dataset_kind="synthetic")
        self.assertEqual(report["dataset_kind"], "synthetic")
        raw = report["raw_input"]
        p3 = report["phase3_context_reranker"]
        self.assertLess(p3["cer"], raw["cer"])
        self.assertGreater(p3["top1_accuracy"], raw["top1_accuracy"])
        self.assertEqual(p3["false_correction_rate"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
