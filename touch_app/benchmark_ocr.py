"""Benchmark installed Arabic OCR engines on real PNG samples saved by touch_app.

Expects pairs of files in touch_app/captures/{word,letter}/:
  sample_00001.png
  sample_00001.json  ->  {"mode": "word", "label": "أشتي", ...}

Gracefully skips any OCR backend that is not installed (never fabricates scores).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from candidate_generation import ArabicCandidateGenerator
from correction import ArabicContextReranker
from evaluate import evaluate_predictions
from ocr_engine import load_ocr_backend, preprocess_handwriting_image


def collect_labeled_captures(captures_dir: Path) -> List[Dict[str, object]]:
    items: List[Dict[str, object]] = []
    if not captures_dir.exists():
        return items
    for meta_path in sorted(captures_dir.rglob("*.json")):
        png_path = meta_path.with_suffix(".png")
        if not png_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        label = str(meta.get("label", "")).strip()
        if not label:
            continue
        items.append({
            "png_path": png_path,
            "mode": str(meta.get("mode", "word")),
            "label": label,
            "context_text": str(meta.get("context_text", "")),
        })
    return items


def main() -> None:
    captures_dir = APP_DIR / "captures"
    samples = collect_labeled_captures(captures_dir)
    if not samples:
        print(f"No labeled PNG samples found in {captures_dir}.")
        print("Enable 'حفظ عينة: تشغيل' in the touch UI, write a label in the test box, draw, and click 'تعرّف'.")
        return

    gen = ArabicCandidateGenerator.from_json(APP_DIR / "vocab_registry.json")
    reranker = ArabicContextReranker(gen)

    report: Dict[str, object] = {"sample_count": len(samples), "dataset_kind": "real", "backends": {}}
    for backend_name in ("easyocr", "paddleocr", "trocr", "tesseract"):
        backend = load_ocr_backend(backend_name)
        if not backend.available:
            report["backends"][backend_name] = {"status": "not_installed"}
            continue

        raw_recs = []
        nlp_recs = []
        for s in samples:
            prep = preprocess_handwriting_image(Path(s["png_path"]).read_bytes())
            if not prep.has_ink:
                continue
            t0 = time.perf_counter()
            out = backend.recognize(prep.image, mode=str(s["mode"]))
            ocr_ms = (time.perf_counter() - t0) * 1000.0
            raw_text = str(out.get("raw_text", ""))

            t1 = time.perf_counter()
            nlp = reranker.rerank(raw_text, context_text=str(s["context_text"]), k=3)
            nlp_ms = (time.perf_counter() - t1) * 1000.0

            raw_recs.append({
                "clean_text": s["label"],
                "noisy_text": raw_text,
                "pred_text": raw_text,
                "top3_texts": [raw_text],
                "abstained": False,
                "latency_ms": ocr_ms,
            })
            nlp_recs.append({
                "clean_text": s["label"],
                "noisy_text": raw_text,
                "pred_text": nlp["corrected_text"],
                "top3_texts": [c["text"] for c in nlp["candidates"]],
                "abstained": nlp["abstained"],
                "latency_ms": ocr_ms + nlp_ms,
            })

        report["backends"][backend_name] = {
            "status": "evaluated",
            "raw_ocr": evaluate_predictions(raw_recs),
            "ocr_plus_wasel_nlp": evaluate_predictions(nlp_recs),
        }

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
