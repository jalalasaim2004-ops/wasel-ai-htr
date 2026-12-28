"""Automated unit & HTTP integration tests for Wasel AI touch_app MVP."""

from __future__ import annotations

import base64
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent.parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from server import create_handler, make_lookup_key, preserve_surface, suggest_top_k, FALLBACK_VOCAB

# Minimal valid 1x1 PNG (68 bytes)
MIN_PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+ip1sAAAAASUVORK5CYII="
)
MIN_PNG_DATA_URL = "data:image/png;base64," + base64.b64encode(MIN_PNG_BYTES).decode("ascii")


class TestTouchApp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls._tmp.name)
        handler = create_handler(
            vocab_path=cls.tmp_path / "missing_vocab.json",
            captures_dir=cls.tmp_path / "captures",
        )
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        cls.port = cls.server.server_address[1]
        cls.base_url = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls._tmp.cleanup()

    def _get_json(self, path: str):
        with urllib.request.urlopen(f"{self.base_url}{path}") as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def _post_json(self, path: str, payload: dict):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))

    def test_01_surface_and_lookup_separation(self):
        orig = "\u200f أَشتي  مُسَاعَدَة "
        self.assertEqual(preserve_surface(orig), "أَشتي مُسَاعَدَة")
        self.assertEqual(make_lookup_key(orig), "اشتي مساعده")
        # Original string untouched
        self.assertIn("أَ", orig)

    def test_02_suggest_top_k_preserves_original_arabic(self):
        cands = suggest_top_k("اشتي", FALLBACK_VOCAB, k=3)
        self.assertEqual(len(cands), 3)
        self.assertEqual(cands[0]["text"], "أشتي")
        self.assertEqual(cands[0]["dialect"], "Yemeni")

    def test_03_health_endpoint(self):
        status, data = self._get_json("/health")
        self.assertEqual(status, 200)
        self.assertEqual(data["status"], "ok")
        self.assertTrue(data["offline_ready"])
        self.assertEqual(data["vocab_count"], len(FALLBACK_VOCAB))

    def test_04_index_html_served(self):
        with urllib.request.urlopen(f"{self.base_url}/") as resp:
            html = resp.read().decode("utf-8")
            self.assertEqual(resp.status, 200)
            self.assertIn("dir=\"rtl\"", html)
            self.assertIn("drawCanvas", html)

    def test_05_suggest_endpoint_and_abstention(self):
        status, data = self._post_json("/suggest", {"text": "مساعده", "k": 3})
        self.assertEqual(status, 200)
        self.assertEqual(data["candidates"][0]["text"], "مساعدة")
        self.assertFalse(data["abstained"])

        status2, data2 = self._post_json("/suggest", {"text": "zzzzzzzz", "k": 3})
        self.assertEqual(status2, 200)
        self.assertTrue(data2["abstained"])

    def test_06_recognize_accepts_png_and_saves_sample(self):
        status, data = self._post_json(
            "/recognize",
            {"mode": "word", "image_data": MIN_PNG_DATA_URL, "save_sample": True, "label": "أشتي"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["status"], "ocr_not_attached")
        self.assertEqual(data["mode"], "word")
        self.assertIsNotNone(data["saved_file"])
        saved_png = self.tmp_path / "captures" / data["saved_file"]
        self.assertTrue(saved_png.exists())

    def test_07_recognize_rejects_invalid_image(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post_json("/recognize", {"mode": "word", "image_data": "not-a-png"})
        self.assertEqual(ctx.exception.code, 400)

    def test_08_speak_endpoint(self):
        status, data = self._post_json("/speak", {"text": "السلام عليكم"})
        self.assertEqual(status, 200)
        self.assertEqual(data["status"], "tts_fallback_client")
        self.assertEqual(data["text"], "السلام عليكم")

    def test_09_recognize_saves_dual_modality_strokes_and_metadata(self):
        sample_strokes = [
            {
                "stroke_id": 0,
                "points": [
                    {"x": 120.5, "y": 80.25, "t": 0.0, "state": "pen_down"},
                    {"x": 115.0, "y": 82.0, "t": 16.5, "state": "pen_move"},
                    {"x": 110.25, "y": 84.75, "t": 33.0, "state": "pen_up"},
                ],
            }
        ]
        status, data = self._post_json(
            "/recognize",
            {
                "mode": "sentence",
                "writing_mode": "connected",
                "language": "ar",
                "writer_id": "writer_test_01",
                "device_type": "touch_finger",
                "session_id": "sess-123",
                "canvas": {"width": 800, "height": 300},
                "strokes": sample_strokes,
                "image_data": MIN_PNG_DATA_URL,
                "save_sample": True,
                "label": "أريد ماء",
            },
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["mode"], "sentence")
        self.assertEqual(data["num_strokes"], 1)
        self.assertEqual(data["num_points"], 3)
        self.assertIsNotNone(data["saved_file"])
        self.assertIsNotNone(data["saved_strokes_file"])
        self.assertIsNotNone(data["saved_metadata_file"])

        strokes_path = self.tmp_path / "captures" / data["saved_strokes_file"]
        meta_path = self.tmp_path / "captures" / data["saved_metadata_file"]
        self.assertTrue(strokes_path.exists())
        self.assertTrue(meta_path.exists())

        saved_strokes = json.loads(strokes_path.read_text(encoding="utf-8"))
        self.assertEqual(saved_strokes["canvas"], {"width": 800.0, "height": 300.0})
        self.assertEqual(saved_strokes["strokes"][0]["points"][0]["x"], 120.5)
        self.assertEqual(saved_strokes["strokes"][0]["points"][2]["state"], "pen_up")

        saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for key in (
            "sample_id",
            "writer_id",
            "language",
            "ground_truth",
            "image_path",
            "strokes_path",
            "timestamp",
            "device_type",
            "writing_mode",
            "session_id",
        ):
            self.assertIn(key, saved_meta)
        self.assertEqual(saved_meta["writer_id"], "writer_test_01")
        self.assertEqual(saved_meta["ground_truth"], "أريد ماء")
        self.assertEqual(saved_meta["device_type"], "touch_finger")

    def test_10_recognize_rejects_invalid_strokes(self):
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._post_json(
                "/recognize",
                {
                    "mode": "word",
                    "image_data": MIN_PNG_DATA_URL,
                    "strokes": [{"stroke_id": 0, "points": [{"x": 10}]}],  # missing y
                },
            )
        self.assertEqual(ctx.exception.code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
