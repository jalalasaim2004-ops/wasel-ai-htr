"""Unit tests for Wasel AI touch_app OCR adapter & handwriting preprocessing."""

from __future__ import annotations

import io
import sys
import unittest
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from ocr_engine import (
    HAS_IMAGE_LIBS,
    StubOCRBackend,
    load_ocr_backend,
    preprocess_handwriting_image,
)


def _make_png(draw_stroke: bool) -> bytes:
    from PIL import Image, ImageDraw
    img = Image.new("RGB", (320, 160), (255, 255, 255))
    if draw_stroke:
        draw = ImageDraw.Draw(img)
        draw.line([(80, 90), (220, 90)], fill=(15, 23, 42), width=10)
        # Small Arabic-like dot above stroke
        draw.ellipse([(140, 50), (156, 66)], fill=(15, 23, 42))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestOCREngine(unittest.TestCase):
    @unittest.skipUnless(HAS_IMAGE_LIBS, "Pillow and NumPy required")
    def test_01_blank_image_detected(self):
        res = preprocess_handwriting_image(_make_png(draw_stroke=False))
        self.assertFalse(res.has_ink)
        self.assertEqual(res.ink_ratio, 0.0)
        self.assertIsNone(res.bbox)

    @unittest.skipUnless(HAS_IMAGE_LIBS, "Pillow and NumPy required")
    def test_02_stroke_cropped_padded_and_resized(self):
        res = preprocess_handwriting_image(_make_png(draw_stroke=True), pad_px=20, target_height=128)
        self.assertTrue(res.has_ink)
        self.assertGreater(res.ink_ratio, 0.0)
        self.assertEqual(res.original_size, (320, 160))
        self.assertEqual(res.processed_size[1], 128)
        self.assertIsNotNone(res.bbox)
        # Ensure dot above stroke was included in bbox (y0 <= 52)
        self.assertLessEqual(res.bbox[1], 52)

    def test_03_stub_backend_never_fabricates_text(self):
        backend = StubOCRBackend()
        out = backend.recognize(None, mode="word")
        self.assertEqual(out["status"], "ocr_not_attached")
        self.assertEqual(out["raw_text"], "")
        self.assertEqual(out["confidence"], 0.0)

    def test_04_load_backend_auto_is_safe(self):
        backend = load_ocr_backend("stub")
        self.assertEqual(backend.name, "not_attached_stub")
        self.assertFalse(backend.available)

    def test_05_paddleocr_missing_falls_back_safely(self):
        backend = load_ocr_backend("paddleocr")
        # Either PaddleOCR is actually installed or it falls back cleanly to Stub
        self.assertIn(backend.name, ("paddleocr_ar", "not_attached_stub"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
