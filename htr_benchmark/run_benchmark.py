"""Isolated offline ONNX benchmark for Smaail0/handwriting-reader models on Wasel AI captures.

Does NOT modify any files in touch_app/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"
CAPTURES_DIR = ROOT.parent / "touch_app" / "captures"

# Known visual ground truth verified by inspecting the 2 existing PNGs
GROUND_TRUTH = {
    "letter/sample_00001.png": "ماء",
    "word/sample_00001.png": "جلال",
}

sys.path.insert(0, str(ROOT / "hr_ref"))
from charset import Charset  # noqa: E402
from preprocess import pad_width, preprocess  # noqa: E402
from text import from_output  # noqa: E402


def tight_crop(img: Image.Image, pad_px: int = 16, threshold: int = 230) -> Image.Image:
    gray = np.asarray(img.convert("L"))
    ys, xs = np.where(gray < threshold)
    if len(xs) == 0:
        return img
    y0 = max(0, int(ys.min()) - pad_px)
    y1 = min(gray.shape[0], int(ys.max()) + pad_px + 1)
    x0 = max(0, int(xs.min()) - pad_px)
    x1 = min(gray.shape[1], int(xs.max()) + pad_px + 1)
    return img.crop((x0, y0, x1, y1))


def load_model(name: str):
    onnx_path = MODELS_DIR / f"{name}.onnx"
    meta_path = MODELS_DIR / f"{name}.json"
    sidecar = json.loads(meta_path.read_text(encoding="utf-8"))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    meta = session.get_modelmeta().custom_metadata_map
    charset = Charset(meta.get("charset") or sidecar["charset"])
    height = int(meta.get("height") or sidecar.get("height", 64))
    script = meta.get("script") or sidecar.get("script", "arabic")
    rtl = (meta.get("rtl") == "1") if "rtl" in meta else bool(sidecar.get("rtl", False))
    input_name = session.get_inputs()[0].name
    size_mb = onnx_path.stat().st_size / (1024 * 1024)
    return {
        "name": name,
        "session": session,
        "charset": charset,
        "height": height,
        "script": script,
        "rtl": rtl,
        "input_name": input_name,
        "size_mb": size_mb,
    }


def predict(model: dict, img: Image.Image) -> tuple[str, float, float]:
    t0 = time.perf_counter()
    x = pad_width(preprocess(img, height=model["height"], rtl=model["rtl"]))[None, None]
    logits = model["session"].run(None, {model["input_name"]: x})[0][0]
    ids = logits.argmax(-1)
    raw = model["charset"].decode_greedy(ids)
    text = from_output(raw, model["script"])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    # simple mean max softmax confidence on non-blank emitted frames
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    probs = exp / exp.sum(axis=-1, keepdims=True)
    max_probs = probs.max(axis=-1)
    non_blank = ids != 0
    conf = float(max_probs[non_blank].mean()) if non_blank.any() else 0.0
    return text, conf, elapsed_ms


def edit_distance(a: str, b: str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if ca == cb else 1))
            prev = cur
    return dp[-1]


def main() -> None:
    samples = sorted(CAPTURES_DIR.rglob("*.png"))
    if not samples:
        print("No PNG samples found in", CAPTURES_DIR)
        return

    print(f"Found {len(samples)} capture(s) in {CAPTURES_DIR}")
    for model_name in ("ar", "joint"):
        model = load_model(model_name)
        print(
            f"\n=== Model: {model_name}.onnx | size={model['size_mb']:.2f} MB "
            f"| script={model['script']} | rtl={model['rtl']} | classes={model['charset'].num_classes} ==="
        )
        # warmup
        dummy = Image.new("RGB", (200, 64), "white")
        _ = predict(model, dummy)

        for variant in ("raw", "tight_crop"):
            print(f"  -- Mode: {variant} --")
            for p in samples:
                rel = p.relative_to(CAPTURES_DIR).as_posix()
                gt = GROUND_TRUTH.get(rel, "")
                img = Image.open(p)
                # Composite alpha onto white background if RGBA
                if img.mode in ("RGBA", "LA"):
                    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
                    bg.alpha_composite(img)
                    img = bg.convert("RGB")
                else:
                    img = img.convert("RGB")
                if variant == "tight_crop":
                    img = tight_crop(img, pad_px=16, threshold=230)
                pred, conf, ms = predict(model, img)
                cer_str = ""
                if gt:
                    cer = edit_distance(pred, gt) / max(1, len(gt))
                    cer_str = f" | GT='{gt}' | CER={cer:.2%}"
                print(f"    {rel} ({img.size[0]}x{img.size[1]}): pred='{pred}' | conf={conf:.3f} | {ms:.1f} ms{cer_str}")


if __name__ == "__main__":
    main()
