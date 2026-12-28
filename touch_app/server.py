"""Minimal, zero-dependency local backend for the Wasel AI Arabic Touchscreen MVP.

Designed to run offline on Raspberry Pi 4/5 (Kiosk Mode) or Windows for local UI/UX testing.
Uses Python Standard Library only; OCR (EasyOCR / TrOCR-ONNX), Wasel AI NLP (Phase 2/3),
and Offline TTS (Piper / espeak-ng) plug cleanly into the dedicated handler functions.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import re
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.parse import urlparse

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
CAPTURES_DIR = APP_DIR / "captures"

# Initial read-only fallback vocabulary matching Wasel AI Phase 1 schema (MSA + Yemeni).
# External vocab_registry.json can be dropped into touch_app/vocab_registry.json for zero-retrain expansion.
DEFAULT_VOCAB_PATH = APP_DIR / "vocab_registry.json"

FALLBACK_VOCAB: List[Dict[str, str]] = [
    {"expression": "السلام عليكم", "dialect": "MSA", "category": "common_social_expressions"},
    {"expression": "مرحبا", "dialect": "MSA", "category": "common_social_expressions"},
    {"expression": "شكرا", "dialect": "MSA", "category": "common_social_expressions"},
    {"expression": "نعم", "dialect": "MSA", "category": "daily_communication"},
    {"expression": "لا", "dialect": "MSA", "category": "daily_communication"},
    {"expression": "أريد", "dialect": "MSA", "category": "requests"},
    {"expression": "مساعدة", "dialect": "MSA", "category": "requests"},
    {"expression": "ماء", "dialect": "MSA", "category": "food_and_drinks"},
    {"expression": "طعام", "dialect": "MSA", "category": "food_and_drinks"},
    {"expression": "دواء", "dialect": "MSA", "category": "health_and_emergencies"},
    {"expression": "طبيب", "dialect": "MSA", "category": "health_and_emergencies"},
    {"expression": "مستشفى", "dialect": "MSA", "category": "health_and_emergencies"},
    {"expression": "أين", "dialect": "MSA", "category": "questions"},
    {"expression": "متى", "dialect": "MSA", "category": "questions"},
    {"expression": "كيف", "dialect": "MSA", "category": "questions"},
    {"expression": "تمام", "dialect": "Yemeni", "category": "daily_communication"},
    {"expression": "ذلحين", "dialect": "Yemeni", "category": "daily_communication"},
    {"expression": "شوية", "dialect": "Yemeni", "category": "daily_communication"},
    {"expression": "مافيش", "dialect": "Yemeni", "category": "daily_communication"},
    {"expression": "موجود", "dialect": "Yemeni", "category": "daily_communication"},
    {"expression": "أشتي", "dialect": "Yemeni", "category": "requests"},
    {"expression": "ما أشتيش", "dialect": "Yemeni", "category": "requests"},
    {"expression": "فين", "dialect": "Yemeni", "category": "questions"},
    {"expression": "إيش", "dialect": "Yemeni", "category": "questions"},
    {"expression": "ليش", "dialect": "Yemeni", "category": "questions"},
    {"expression": "تعبان", "dialect": "Yemeni", "category": "health_and_emergencies"},
    {"expression": "حياك الله", "dialect": "Yemeni", "category": "common_social_expressions"},
    {"expression": "الله يحفظك", "dialect": "Yemeni", "category": "common_social_expressions"},
]

from candidate_generation import ArabicCandidateGenerator, make_lookup_key, preserve_surface
from correction import ArabicContextReranker
from ocr_engine import load_ocr_backend, preprocess_handwriting_image


def load_vocabulary(path: Path = DEFAULT_VOCAB_PATH) -> List[Dict[str, object]]:
    if path.exists():
        payload = json.loads(path.read_text(encoding="utf-8"))
        entries = payload.get("entries", [])
        if isinstance(entries, list) and entries:
            return [
                {
                    "id": str(e.get("id", f"v_{i:04d}")),
                    "expression": preserve_surface(str(e["expression"])),
                    "dialect": str(e.get("dialect", "MSA")),
                    "category": str(e.get("category", "general")),
                    "priority": float(e.get("priority", 1.0)),
                    "verified_by_native": bool(e.get("verified_by_native", True)),
                }
                for i, e in enumerate(entries)
                if isinstance(e, dict) and e.get("expression")
            ]
    return list(FALLBACK_VOCAB)


def suggest_top_k(query_text: str, vocab: List[Dict[str, object]], k: int = 3) -> List[Dict[str, object]]:
    """Use Wasel AI Phase 2 ArabicCandidateGenerator (Trie + confusion-weighted distance)."""
    gen = ArabicCandidateGenerator(entries=vocab)
    return gen.generate(query_text, k=k)["candidates"]


def validate_strokes(strokes: object) -> List[Dict[str, object]]:
    """Validate raw stroke trajectories without discarding or mutating coordinates."""
    if strokes is None or strokes == []:
        return []
    if not isinstance(strokes, list):
        raise ValueError("strokes must be a list of stroke objects.")
    cleaned: List[Dict[str, object]] = []
    for s_idx, stroke in enumerate(strokes):
        if not isinstance(stroke, dict):
            raise ValueError(f"stroke[{s_idx}] must be an object.")
        points = stroke.get("points", [])
        if not isinstance(points, list):
            raise ValueError(f"stroke[{s_idx}].points must be a list.")
        stroke_id = stroke.get("stroke_id", s_idx)
        out_points: List[Dict[str, object]] = []
        for p_idx, pt in enumerate(points):
            if not isinstance(pt, dict):
                raise ValueError(f"stroke[{s_idx}].points[{p_idx}] must be an object.")
            if "x" not in pt or "y" not in pt:
                raise ValueError(f"stroke[{s_idx}].points[{p_idx}] must include x and y.")
            state = str(pt.get("state", "pen_move"))
            if state not in ("pen_down", "pen_move", "pen_up"):
                state = "pen_move"
            out_points.append({
                "x": float(pt["x"]),
                "y": float(pt["y"]),
                "t": float(pt.get("t", 0.0)),
                "state": state,
            })
        if out_points:
            cleaned.append({
                "stroke_id": int(stroke_id),
                "points": out_points,
            })
    return cleaned


def decode_png_data_url(data_url: str) -> bytes:
    """Validate and decode a base64 PNG data URL sent by HTML5 Canvas."""
    prefix = "data:image/png;base64,"
    if not isinstance(data_url, str) or not data_url.startswith(prefix):
        raise ValueError("image_data must be a valid 'data:image/png;base64,...' string.")
    b64_part = data_url[len(prefix):]
    raw = base64.b64decode(b64_part, validate=True)
    if len(raw) < 24 or not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("Decoded payload is not a valid PNG image.")
    return raw


def create_handler(
    vocab_path: Path = DEFAULT_VOCAB_PATH,
    captures_dir: Path = CAPTURES_DIR,
    ocr_backend_name: str = "auto",
):
    cached_gen = {"mtime": None, "gen": None}
    ocr_backend = load_ocr_backend(ocr_backend_name)

    def _get_generator() -> ArabicCandidateGenerator:
        if vocab_path.exists():
            mtime = vocab_path.stat().st_mtime
            if cached_gen["gen"] is None or cached_gen["mtime"] != mtime:
                cached_gen["gen"] = ArabicCandidateGenerator.from_json(vocab_path)
                cached_gen["mtime"] = mtime
            return cached_gen["gen"]
        if cached_gen["gen"] is None or cached_gen["mtime"] is not None:
            cached_gen["gen"] = ArabicCandidateGenerator(entries=FALLBACK_VOCAB)
            cached_gen["mtime"] = None
        return cached_gen["gen"]

    class TouchAppHandler(BaseHTTPRequestHandler):
        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _read_json_body(self) -> dict:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 10 * 1024 * 1024:
                raise ValueError("Invalid request body length.")
            raw = self.rfile.read(length)
            return json.loads(raw.decode("utf-8"))

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return  # Keep console clean during local testing / kiosk mode

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            route = parsed.path

            if route == "/health":
                gen = _get_generator()
                self._send_json(200, {
                    "status": "ok",
                    "app": "wasel_touch_mvp",
                    "offline_ready": True,
                    "ocr_engine": ocr_backend.name,
                    "ocr_available": ocr_backend.available,
                    "nlp_engine": "phase3_trie_confusion_context_reranker",
                    "tts_engine": "browser_speech_or_offline_pending",
                    "vocab_count": len(gen.entries),
                    "vocab_source": str(vocab_path) if vocab_path.exists() else "fallback_builtin",
                })
                return

            if route == "/vocab":
                vocab = load_vocabulary(vocab_path)
                self._send_json(200, {"count": len(vocab), "entries": vocab})
                return

            # Serve static files safely inside STATIC_DIR
            rel_path = "index.html" if route in ("/", "/index.html") else route.lstrip("/")
            target = (STATIC_DIR / rel_path).resolve()
            if not str(target).startswith(str(STATIC_DIR.resolve())) or not target.is_file():
                self._send_json(404, {"error": "Not found"})
                return

            mime_type, _ = mimetypes.guess_type(str(target))
            content = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", f"{mime_type or 'application/octet-stream'}; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            route = parsed.path

            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON request: {exc}"})
                return

            if route == "/suggest":
                text = str(body.get("text", ""))
                context = str(body.get("context", ""))
                k = int(body.get("k", 3))
                k = max(1, min(k, 10))
                gen = _get_generator()
                reranker = ArabicContextReranker(gen)
                result = reranker.rerank(text, context_text=context, k=k)
                self._send_json(200, result)
                return

            if route == "/recognize":
                mode = str(body.get("mode", "word"))
                if mode not in ("word", "letter", "sentence"):
                    self._send_json(400, {"error": "mode must be 'word', 'letter', or 'sentence'"})
                    return

                image_data = body.get("image_data", "")
                context = str(body.get("context", ""))
                save_sample = bool(body.get("save_sample", False))
                label = preserve_surface(str(body.get("label", "")))
                writer_id = str(body.get("writer_id", "unknown")).strip() or "unknown"
                language = str(body.get("language", "ar")).strip() or "ar"
                if language not in ("ar", "en", "mixed"):
                    language = "ar"
                device_type = str(body.get("device_type", "unknown")).strip() or "unknown"
                writing_mode = str(body.get("writing_mode", mode)).strip() or mode
                session_id = str(body.get("session_id", "")).strip()
                canvas_info = body.get("canvas") if isinstance(body.get("canvas"), dict) else {}

                try:
                    png_bytes = decode_png_data_url(image_data)
                    strokes = validate_strokes(body.get("strokes"))
                except ValueError as exc:
                    self._send_json(400, {"error": str(exc)})
                    return

                prep = preprocess_handwriting_image(png_bytes)

                saved_file = None
                saved_strokes_file = None
                saved_metadata_file = None
                num_strokes = len(strokes)
                num_points = sum(len(s["points"]) for s in strokes)

                if save_sample:
                    mode_dir = captures_dir / mode
                    mode_dir.mkdir(parents=True, exist_ok=True)
                    idx = 1
                    while True:
                        candidate = mode_dir / f"sample_{idx:05d}.png"
                        if not candidate.exists():
                            sample_id = f"{mode}_{idx:05d}"
                            candidate.write_bytes(png_bytes)
                            saved_file = str(candidate.relative_to(captures_dir))

                            if strokes:
                                strokes_file = mode_dir / f"sample_{idx:05d}.strokes.json"
                                strokes_file.write_text(
                                    json.dumps(
                                        {
                                            "sample_id": sample_id,
                                            "canvas": {
                                                "width": float(canvas_info.get("width", 0)),
                                                "height": float(canvas_info.get("height", 0)),
                                            },
                                            "strokes": strokes,
                                        },
                                        ensure_ascii=False,
                                    ),
                                    encoding="utf-8",
                                )
                                saved_strokes_file = str(strokes_file.relative_to(captures_dir))

                            meta_file = mode_dir / f"sample_{idx:05d}.json"
                            meta_file.write_text(
                                json.dumps(
                                    {
                                        "sample_id": sample_id,
                                        "writer_id": writer_id,
                                        "language": language,
                                        "mode": mode,
                                        "writing_unit": mode,
                                        "writing_mode": writing_mode,
                                        "device_type": device_type,
                                        "session_id": session_id,
                                        "timestamp": datetime.now(timezone.utc).isoformat(),
                                        "label": label,
                                        "ground_truth": label,
                                        "image_path": saved_file,
                                        "strokes_path": saved_strokes_file,
                                        "num_strokes": num_strokes,
                                        "num_points": num_points,
                                        "bytes": len(png_bytes),
                                        "preprocess": prep.to_metadata(),
                                    },
                                    ensure_ascii=False,
                                ),
                                encoding="utf-8",
                            )
                            saved_metadata_file = str(meta_file.relative_to(captures_dir))
                            break
                        idx += 1

                if not ocr_backend.available:
                    self._send_json(200, {
                        "status": "ocr_not_attached",
                        "ocr_engine": ocr_backend.name,
                        "mode": mode,
                        "image_bytes": len(png_bytes),
                        "num_strokes": num_strokes,
                        "num_points": num_points,
                        "preprocess": prep.to_metadata(),
                        "raw_text": "",
                        "corrected_text": "",
                        "candidates": [],
                        "abstained": True,
                        "saved_file": saved_file,
                        "saved_strokes_file": saved_strokes_file,
                        "saved_metadata_file": saved_metadata_file,
                        "message": (
                            "تمت معالجة الصورة بنجاح، لكن لم يُثبَّت محرك OCR عربي بعد "
                            "(EasyOCR أو TrOCR-ONNX أو Tesseract)."
                        ),
                    })
                    return

                if not prep.has_ink:
                    self._send_json(200, {
                        "status": "no_ink",
                        "ocr_engine": ocr_backend.name,
                        "mode": mode,
                        "image_bytes": len(png_bytes),
                        "num_strokes": num_strokes,
                        "num_points": num_points,
                        "preprocess": prep.to_metadata(),
                        "raw_text": "",
                        "corrected_text": "",
                        "candidates": [],
                        "abstained": True,
                        "saved_file": saved_file,
                        "saved_strokes_file": saved_strokes_file,
                        "saved_metadata_file": saved_metadata_file,
                        "message": "اللوحة لا تحتوي على كتابة واضحة. حاول الكتابة بسُمك أوضح.",
                    })
                    return

                ocr_out = ocr_backend.recognize(prep.image, mode=mode)
                raw_text = str(ocr_out.get("raw_text", "")).strip()
                gen = _get_generator()
                reranker = ArabicContextReranker(gen)
                nlp_out = reranker.rerank(raw_text, context_text=context, k=3) if raw_text else {
                    "candidates": [],
                    "corrected_text": "",
                    "auto_corrected": False,
                    "abstained": True,
                    "reason": "empty_ocr",
                }
                self._send_json(200, {
                    "status": ocr_out.get("status", "ok"),
                    "ocr_engine": ocr_backend.name,
                    "ocr_confidence": ocr_out.get("confidence", 0.0),
                    "mode": mode,
                    "image_bytes": len(png_bytes),
                    "num_strokes": num_strokes,
                    "num_points": num_points,
                    "preprocess": prep.to_metadata(),
                    "raw_text": raw_text,
                    "corrected_text": nlp_out.get("corrected_text", raw_text),
                    "auto_corrected": nlp_out.get("auto_corrected", False),
                    "candidates": nlp_out.get("candidates", []),
                    "abstained": nlp_out.get("abstained", True),
                    "saved_file": saved_file,
                    "saved_strokes_file": saved_strokes_file,
                    "saved_metadata_file": saved_metadata_file,
                    "message": "تم التعرّف وتطبيق التصحيح السياقي بنجاح." if raw_text else "لم يتم استخراج نص واضح.",
                })
                return

            if route == "/speak":
                text = preserve_surface(str(body.get("text", "")))
                if not text:
                    self._send_json(400, {"error": "text must be non-empty"})
                    return
                # Hook point: attach Piper TTS (Arabic ONNX) or espeak-ng on Raspberry Pi.
                self._send_json(200, {
                    "status": "tts_fallback_client",
                    "text": text,
                    "message": "لم يُربَط Piper TTS محليًا بعد؛ ستستخدم الواجهة نطق المتصفح عند توفره.",
                })
                return

            self._send_json(404, {"error": "Not found"})

    return TouchAppHandler


def main(host: str = "127.0.0.1", port: int = 8765) -> None:
    import sys
    if len(sys.argv) >= 2 and sys.argv[1].isdigit():
        port = int(sys.argv[1])
    server = ThreadingHTTPServer((host, port), create_handler())
    print(f"Wasel AI Touch MVP running at http://{host}:{port}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
