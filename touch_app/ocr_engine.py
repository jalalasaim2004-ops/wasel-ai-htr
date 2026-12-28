"""Pluggable Arabic OCR/HTR adapter and handwriting image preprocessing for Wasel AI.

Zero mandatory heavy dependencies:
  - Uses Pillow + NumPy (when available) for Arabic handwriting preprocessing
    (grayscale, binarization, tight crop around strokes + dots, padding, resize).
  - Automatically detects and connects to any installed backend:
      1. Local ONNX Runtime HTR (`onnxruntime`, `WASEL_ONNX_MODEL` + sidecar `.json`)
      2. EasyOCR (`easyocr`, lang=['ar'])
      3. PaddleOCR (`paddleocr`, model='arabic_PP-OCRv3_mobile_rec')
      4. TrOCR / Hugging Face (`transformers`, VisionEncoderDecoderModel)
      5. Tesseract (`pytesseract`, lang='ara')
  - If no OCR library is installed, returns an honest 'ocr_not_attached' status
    and NEVER fabricates fake recognition predictions.

Select a backend explicitly with environment variable:
  WASEL_OCR_BACKEND=onnx | easyocr | paddleocr | trocr | tesseract | auto
  WASEL_ONNX_MODEL=<path_to_onnx_file>           (optional; defaults to htr_benchmark/models/ar.onnx)
  WASEL_TROCR_MODEL=<hf_model_id_or_local_path>  (optional, for trocr backend)
  WASEL_PADDLE_MODEL=<model_name>                (optional, default: arabic_PP-OCRv3_mobile_rec)
"""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

try:
    import numpy as np
    from PIL import Image
    HAS_IMAGE_LIBS = True
except Exception:
    np = None  # type: ignore[assignment]
    Image = None  # type: ignore[assignment]
    HAS_IMAGE_LIBS = False


@dataclass
class PreprocessResult:
    has_ink: bool
    original_size: Tuple[int, int]
    processed_size: Tuple[int, int]
    ink_ratio: float
    bbox: Optional[Tuple[int, int, int, int]]
    image: object = None  # PIL.Image.Image when HAS_IMAGE_LIBS is True

    def to_metadata(self) -> Dict[str, object]:
        return {
            "has_ink": self.has_ink,
            "original_size": list(self.original_size),
            "processed_size": list(self.processed_size),
            "ink_ratio": round(self.ink_ratio, 5),
            "bbox": list(self.bbox) if self.bbox else None,
        }


def preprocess_handwriting_image(
    png_bytes: bytes,
    threshold: int = 200,
    pad_px: int = 24,
    target_height: int = 128,
) -> PreprocessResult:
    """Clean, crop, pad, and normalize an Arabic touchscreen PNG before OCR."""
    if not HAS_IMAGE_LIBS:
        return PreprocessResult(
            has_ink=True,
            original_size=(0, 0),
            processed_size=(0, 0),
            ink_ratio=0.0,
            bbox=None,
            image=None,
        )

    img = Image.open(io.BytesIO(png_bytes)).convert("L")
    orig_w, orig_h = img.size
    arr = np.asarray(img, dtype=np.uint8)

    # Dark pixels represent ink on white canvas
    ink_mask = arr < threshold
    ink_pixels = int(ink_mask.sum())
    total_pixels = max(1, arr.size)
    ink_ratio = ink_pixels / total_pixels

    if ink_pixels == 0:
        return PreprocessResult(
            has_ink=False,
            original_size=(orig_w, orig_h),
            processed_size=(0, 0),
            ink_ratio=0.0,
            bbox=None,
            image=None,
        )

    ys, xs = np.where(ink_mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1

    # Add padding so Arabic dots (نقاط) and hamzas are never clipped
    px0 = max(0, x0 - pad_px)
    py0 = max(0, y0 - pad_px)
    px1 = min(orig_w, x1 + pad_px)
    py1 = min(orig_h, y1 + pad_px)

    cropped = arr[py0:py1, px0:px1]
    # Clean light background to pure white (255) while keeping ink strokes crisp
    cleaned = np.where(cropped < threshold, cropped, 255).astype(np.uint8)

    pil_clean = Image.fromarray(cleaned, mode="L").convert("RGB")
    cw, ch = pil_clean.size
    scale = target_height / max(1, ch)
    new_w = max(16, int(round(cw * scale)))
    pil_resized = pil_clean.resize((new_w, target_height), Image.Resampling.LANCZOS)

    return PreprocessResult(
        has_ink=True,
        original_size=(orig_w, orig_h),
        processed_size=(new_w, target_height),
        ink_ratio=ink_ratio,
        bbox=(x0, y0, x1, y1),
        image=pil_resized,
    )


class BaseOCRBackend:
    name: str = "base"
    available: bool = False

    def recognize(self, image: object, mode: str = "word") -> Dict[str, object]:
        raise NotImplementedError


class StubOCRBackend(BaseOCRBackend):
    """Explicit placeholder when no OCR engine is installed."""

    name = "not_attached_stub"
    available = False

    def recognize(self, image: object, mode: str = "word") -> Dict[str, object]:
        return {
            "status": "ocr_not_attached",
            "engine": self.name,
            "raw_text": "",
            "confidence": 0.0,
            "message": (
                "تم تجهيز ومعالجة الصورة بنجاح، لكن لا يوجد محرك OCR عربي مثبّت بعد "
                "(EasyOCR أو TrOCR-ONNX أو Tesseract)."
            ),
        }


class EasyOCRBackend(BaseOCRBackend):
    """Adapter for EasyOCR Arabic (`pip install easyocr`)."""

    name = "easyocr_ar"

    def __init__(self, gpu: bool = False) -> None:
        import easyocr  # type: ignore[import-not-found]
        self.reader = easyocr.Reader(["ar"], gpu=gpu)
        self.available = True

    def recognize(self, image: object, mode: str = "word") -> Dict[str, object]:
        arr = np.asarray(image)
        detail = self.reader.readtext(arr, detail=1, paragraph=(mode == "word"))
        if not detail:
            return {"status": "empty_prediction", "engine": self.name, "raw_text": "", "confidence": 0.0}
        texts = []
        confs = []
        for item in detail:
            if len(item) >= 3:
                texts.append(str(item[1]).strip())
                confs.append(float(item[2]))
        raw_text = " ".join(t for t in texts if t).strip()
        avg_conf = round(sum(confs) / len(confs), 4) if confs else 0.0
        return {
            "status": "ok" if raw_text else "empty_prediction",
            "engine": self.name,
            "raw_text": raw_text,
            "confidence": avg_conf,
        }


class PaddleOCRBackend(BaseOCRBackend):
    """Adapter for lightweight PaddleOCR Arabic (`pip install paddleocr paddlepaddle`)."""

    name = "paddleocr_ar"

    def __init__(self, model_name: Optional[str] = None) -> None:
        from paddleocr import TextRecognition  # type: ignore[import-not-found]
        self.model_name = model_name or os.environ.get("WASEL_PADDLE_MODEL", "arabic_PP-OCRv3_mobile_rec")
        self.recognizer = TextRecognition(model_name=self.model_name)
        self.available = True

    def recognize(self, image: object, mode: str = "word") -> Dict[str, object]:
        arr = np.asarray(image)
        output = self.recognizer.predict(input=arr, batch_size=1)
        texts = []
        scores = []
        for item in output or []:
            res = item.res if hasattr(item, "res") else item
            if isinstance(res, dict):
                txt = str(res.get("rec_text", "")).strip()
                score = float(res.get("rec_score", 0.0))
                if txt:
                    texts.append(txt)
                    scores.append(score)
        raw_text = " ".join(texts).strip()
        avg_conf = round(sum(scores) / len(scores), 4) if scores else 0.0
        return {
            "status": "ok" if raw_text else "empty_prediction",
            "engine": self.name,
            "raw_text": raw_text,
            "confidence": avg_conf,
        }


class TrOCRBackend(BaseOCRBackend):
    """Adapter for Hugging Face TrOCR (`pip install torch transformers`)."""

    name = "trocr_hf"

    def __init__(self, model_name: Optional[str] = None) -> None:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel  # type: ignore[import-not-found]
        self.model_name = model_name or os.environ.get("WASEL_TROCR_MODEL", "microsoft/trocr-base-handwritten")
        self.processor = TrOCRProcessor.from_pretrained(self.model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(self.model_name)
        self.available = True

    def recognize(self, image: object, mode: str = "word") -> Dict[str, object]:
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values
        generated_ids = self.model.generate(pixel_values)
        raw_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()
        return {
            "status": "ok" if raw_text else "empty_prediction",
            "engine": self.name,
            "raw_text": raw_text,
            "confidence": 0.0,  # Token log-prob calibration to be added in Phase 5
        }


class TesseractBackend(BaseOCRBackend):
    """Adapter for Tesseract Arabic (`pip install pytesseract`)."""

    name = "tesseract_ara"

    def __init__(self) -> None:
        import pytesseract  # type: ignore[import-not-found]
        self.pytesseract = pytesseract
        self.available = True

    def recognize(self, image: object, mode: str = "word") -> Dict[str, object]:
        psm = "10" if mode == "letter" else "7"
        raw_text = self.pytesseract.image_to_string(
            image,
            lang="ara",
            config=f"--psm {psm}",
        ).strip()
        return {
            "status": "ok" if raw_text else "empty_prediction",
            "engine": self.name,
            "raw_text": raw_text,
            "confidence": 0.0,
        }


class OnnxHTRBackend(BaseOCRBackend):
    """Offline lightweight ONNX Runtime CTC backend (Windows & Raspberry Pi 4/5 CPU).

    Works with both custom Wasel AI models (training/export_onnx.py) and
    Smaail0/handwriting-reader models (ar.onnx / joint.onnx).
    """

    name = "onnx_htr_cpu"

    def __init__(self, model_path: Optional[str] = None, threads: int = 1) -> None:
        import onnxruntime as ort  # type: ignore[import-not-found]
        from PIL import ImageOps

        default_model = Path(__file__).resolve().parent.parent / "htr_benchmark" / "models" / "ar.onnx"
        path = Path(model_path or os.environ.get("WASEL_ONNX_MODEL", str(default_model)))
        if not path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {path}")

        sidecar_path = path.with_suffix(".json")
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8")) if sidecar_path.is_file() else {}

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        self.charset = meta.get("charset") or sidecar.get("charset", "")
        if not self.charset:
            raise ValueError("ONNX model metadata/sidecar is missing 'charset'.")
        self.height = int(meta.get("height") or sidecar.get("height", 64))
        self.rtl = (meta.get("rtl") == "1") if "rtl" in meta else bool(sidecar.get("rtl", False))
        self.input_name = self.session.get_inputs()[0].name
        self.model_path = str(path)
        self._ImageOps = ImageOps
        self.available = True

    def _decode_greedy(self, token_ids) -> str:
        out = []
        prev = 0
        for raw_id in token_ids:
            tid = int(raw_id)
            if tid != prev and tid != 0 and 1 <= tid <= len(self.charset):
                out.append(self.charset[tid - 1])
            prev = tid
        return "".join(out)

    def recognize(self, image: object, mode: str = "word") -> Dict[str, object]:
        img = image.convert("L")  # type: ignore[union-attr]
        img = self._ImageOps.autocontrast(img, cutoff=1)
        w, h = img.size
        new_w = max(16, min(2048, int(round(w * self.height / max(1, h)))))
        img = img.resize((new_w, self.height), Image.Resampling.BILINEAR)
        arr = 1.0 - np.asarray(img, dtype=np.float32) / 255.0
        if self.rtl:
            arr = np.ascontiguousarray(arr[:, ::-1])
        pad_w = -(-arr.shape[1] // 4) * 4
        if pad_w != arr.shape[1]:
            arr = np.pad(arr, ((0, 0), (0, pad_w - arr.shape[1])))
        x = arr[None, None].astype(np.float32)

        logits = self.session.run(None, {self.input_name: x})[0][0]
        ids = logits.argmax(axis=-1)
        raw_text = self._decode_greedy(ids).strip()

        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs = exp / exp.sum(axis=-1, keepdims=True)
        non_blank = ids != 0
        conf = float(probs.max(axis=-1)[non_blank].mean()) if non_blank.any() else 0.0

        return {
            "status": "ok" if raw_text else "empty_prediction",
            "engine": self.name,
            "model_path": self.model_path,
            "raw_text": raw_text,
            "confidence": round(conf, 4),
        }


def _try_backend(kind: str) -> Optional[BaseOCRBackend]:
    try:
        if kind == "onnx":
            return OnnxHTRBackend()
        if kind == "easyocr":
            return EasyOCRBackend(gpu=False)
        if kind == "paddleocr":
            return PaddleOCRBackend()
        if kind == "trocr":
            return TrOCRBackend()
        if kind == "tesseract":
            return TesseractBackend()
    except Exception:
        return None
    return None


def load_ocr_backend(preferred: Optional[str] = None) -> BaseOCRBackend:
    """Resolve an available OCR backend cleanly without crashing when libs are absent."""
    choice = (preferred or os.environ.get("WASEL_OCR_BACKEND", "auto")).strip().lower()
    if choice == "stub":
        return StubOCRBackend()
    if choice in ("onnx", "easyocr", "paddleocr", "trocr", "tesseract"):
        backend = _try_backend(choice)
        return backend if backend is not None else StubOCRBackend()
    for candidate in ("onnx", "easyocr", "paddleocr", "trocr", "tesseract"):
        backend = _try_backend(candidate)
        if backend is not None:
            return backend
    return StubOCRBackend()
