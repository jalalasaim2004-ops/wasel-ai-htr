"""Standalone ONNX Runtime evaluator for PaddlePaddle/arabic_PP-OCRv5_mobile_rec_onnx.

No PaddlePaddle or PyYAML dependency required — parses PostProcess.character_dict directly
from inference.yml and runs CTC greedy decoding with onnxruntime on CPU.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image


def parse_ppocr_dict(yml_path: Path) -> List[str]:
    """Parse PostProcess.character_dict entries from PaddleOCR inference.yml without PyYAML."""
    lines = yml_path.read_text(encoding="utf-8").splitlines()
    in_dict = False
    chars: List[str] = []
    base_indent = 0
    for line in lines:
        stripped = line.strip()
        if not in_dict:
            if stripped == "character_dict:":
                in_dict = True
                base_indent = len(line) - len(line.lstrip())
            continue
        if not stripped:
            continue
        indent = len(line) - len(line.lstrip())
        if indent <= base_indent and not stripped.startswith("-"):
            break
        if stripped.startswith("- "):
            val = stripped[2:].strip()
            if (val.startswith("'") and val.endswith("'")) or (val.startswith('"') and val.endswith('"')):
                quote = val[0]
                val = val[1:-1]
                if quote == "'":
                    val = val.replace("''", "'")
            if val == "\\n":
                val = "\n"
            chars.append(val)
    # PaddleOCR CTC convention: index 0 is blank, then dict chars, then space token at end
    return ["<blank>"] + chars + [" "]


def _resize_norm_ppocr(img: Image.Image, img_h: int = 48, min_w: int = 32, max_w: int = 3200) -> np.ndarray:
    """Convert PIL RGB image to (1, 3, 48, W) float32 BGR tensor normalized to [-1, 1]."""
    rgb = img.convert("RGB")
    w, h = rgb.size
    ratio = w / float(max(1, h))
    new_w = max(min_w, min(max_w, int(round(img_h * ratio))))
    # Pad width to multiple of 8 for clean conv alignment
    pad_w = -(-new_w // 8) * 8
    resized = rgb.resize((new_w, img_h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)  # (H, W, 3) RGB
    bgr = arr[:, :, ::-1] / 255.0
    bgr = (bgr - 0.5) / 0.5
    canvas = np.zeros((img_h, pad_w, 3), dtype=np.float32)
    canvas[:, :new_w, :] = bgr
    return canvas.transpose(2, 0, 1)[None, :, :, :]


def _ctc_decode(probs: np.ndarray, chars: List[str]) -> Tuple[str, float]:
    ids = probs.argmax(axis=-1)
    max_p = probs.max(axis=-1)
    out: List[str] = []
    confs: List[float] = []
    prev = 0
    for idx, p in zip(ids.tolist(), max_p.tolist()):
        if idx != 0 and idx != prev and idx < len(chars):
            out.append(chars[idx])
            confs.append(p)
        prev = idx
    text = "".join(out)
    conf = float(np.mean(confs)) if confs else 0.0
    return text, conf


def _has_arabic(text: str) -> bool:
    return any("\u0600" <= ch <= "\u06FF" for ch in text)


def _reverse_arabic_visual(text: str) -> str:
    """PP-OCR Arabic rec models often emit characters in visual left-to-right order."""
    if _has_arabic(text):
        return text[::-1]
    return text


def evaluate_ppocr(
    model_dir: Path,
    samples: List[Dict[str, str]],
    crop_fn,
    crop: bool = True,
    reverse_rtl: bool = True,
) -> Dict:
    import onnxruntime as ort
    from evaluate_fair import EvalRecord, compute_metrics

    onnx_path = model_dir / "inference.onnx"
    yml_path = model_dir / "inference.yml"
    chars = parse_ppocr_dict(yml_path)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 3)

    # Warmup
    session.run(None, {input_name: np.zeros((1, 3, 48, 320), dtype=np.float32)})

    records: List[EvalRecord] = []
    details: List[Dict] = []
    for s in samples:
        img = Image.open(s["image_path"])
        if img.mode in ("RGBA", "LA"):
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            bg.alpha_composite(img)
            img = bg.convert("RGB")
        else:
            img = img.convert("RGB")
        if crop:
            img = crop_fn(img)

        t0 = time.perf_counter()
        x = _resize_norm_ppocr(img, img_h=48)
        probs = session.run(None, {input_name: x})[0][0]
        raw_pred, conf = _ctc_decode(probs, chars)
        pred = _reverse_arabic_visual(raw_pred) if reverse_rtl else raw_pred
        ms = (time.perf_counter() - t0) * 1000.0

        records.append(
            EvalRecord(
                sample_id=s["sample_id"],
                language=s["language"],
                writing_unit=s["writing_unit"],
                ground_truth=s["ground_truth"],
                prediction=pred,
                latency_ms=ms,
            )
        )
        details.append(
            {
                "sample_id": s["sample_id"],
                "gt": s["ground_truth"],
                "raw_pred": raw_pred,
                "pred": pred,
                "conf": round(conf, 3),
                "latency_ms": round(ms, 2),
            }
        )

    metrics = compute_metrics(records, model_size_mb=size_mb)
    suffix = ("crop" if crop else "raw") + ("_rtl" if reverse_rtl else "_ltr")
    return {
        "name": f"ppocrv5_ar_{suffix}",
        "kind": "ppocr_onnx",
        "onnx_path": str(onnx_path),
        "size_mb": size_mb,
        "metrics": metrics.get("overall", metrics),
        "details": details,
        "source": samples[0]["source"] if samples else "none",
    }
