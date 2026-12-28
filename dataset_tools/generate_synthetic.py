"""Synthetic touchscreen-style Arabic & English handwriting image generator.

Strictly for PRETRAINING / AUGMENTATION of Model B (Image Lite-CRNN + CTC).
NEVER mix synthetic images into the locked real writer-independent test set!
Requires: Pillow, NumPy. Optional: arabic_reshaper + python-bidi for proper Arabic joining.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import unicodedata
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


DEFAULT_AR_WORDS = [
    "السلام عليكم", "مرحبا", "شكرا", "نعم", "لا", "أريد", "مساعدة", "ماء", "طعام",
    "دواء", "طبيب", "مستشفى", "أين", "متى", "كيف", "تمام", "ذلحين", "شوية", "مافيش",
    "موجود", "أشتي", "فين", "إيش", "ليش", "تعبان", "الله", "جلال", "بيت", "باب",
    "ثابت", "نور", "ياسر", "أم", "إبراهيم", "آمين", "مؤمن", "شاطئ", "مدرسة", "مستشفى",
    "ب", "ت", "ث", "ن", "ي", "أ", "إ", "آ", "ؤ", "ئ", "ة", "ه", "ى",
]

DEFAULT_EN_WORDS = [
    "hello", "help", "water", "food", "doctor", "yes", "no", "please", "thank you",
    "pain", "home", "medicine", "where", "when", "how", "Wasel AI", "123", "2026",
]


def _shape_arabic(text: str, allow_unshaped: bool = False) -> str:
    """Use arabic_reshaper + python-bidi for joined RTL Arabic glyphs."""
    has_arabic = any("\u0600" <= ch <= "\u06FF" for ch in text)
    try:
        import arabic_reshaper  # type: ignore[import-not-found]
        from bidi.algorithm import get_display  # type: ignore[import-not-found]
        return get_display(arabic_reshaper.reshape(text))
    except Exception as exc:
        if has_arabic and not allow_unshaped:
            raise RuntimeError(
                "Arabic shaping requires 'arabic-reshaper' and 'python-bidi'. "
                "Install them first (`pip install arabic-reshaper python-bidi`) so Arabic glyphs are properly joined RTL."
            ) from exc
        return text


def _load_wasel_vocab(vocab_path: Path | None) -> List[str]:
    if vocab_path and vocab_path.is_file():
        data = json.loads(vocab_path.read_text(encoding="utf-8"))
        words = [str(e["expression"]).strip() for e in data.get("entries", []) if isinstance(e, dict) and e.get("expression")]
        if words:
            return words
    return []


def _find_fonts() -> List[Path]:
    candidates = [
        Path("C:/Windows/Fonts/arial.ttf"),
        Path("C:/Windows/Fonts/tahoma.ttf"),
        Path("C:/Windows/Fonts/seguiemj.ttf"),
        Path("C:/Windows/Fonts/calibri.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansArabic-Regular.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf"),
        Path("/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/freefont/FreeSans.ttf"),
    ]
    found = [p for p in candidates if p.exists()]
    if not found:
        linux_root = Path("/usr/share/fonts")
        if linux_root.exists():
            for p in sorted(linux_root.rglob("*.ttf")):
                name = p.name.lower()
                if any(k in name for k in ("arabic", "naskh", "amiri", "dejavu", "freesans", "noto")):
                    found.append(p)
                    if len(found) >= 6:
                        break
    return found


def render_touch_sample(
    text: str,
    fonts: List[Path],
    rng: random.Random,
    height: int = 64,
    allow_unshaped: bool = False,
) -> Image.Image:
    font_size = rng.randint(36, 54)
    font = ImageFont.truetype(str(rng.choice(fonts)), font_size) if fonts else ImageFont.load_default()
    visual_text = _shape_arabic(text, allow_unshaped=allow_unshaped)

    dummy = Image.new("L", (1024, 160), 255)
    draw = ImageDraw.Draw(dummy)
    bbox = draw.textbbox((20, 20), visual_text, font=font)
    tw = max(32, bbox[2] - bbox[0] + rng.randint(24, 56))
    th = max(48, bbox[3] - bbox[1] + rng.randint(24, 48))

    canvas = Image.new("L", (tw, th), 255)
    draw = ImageDraw.Draw(canvas)
    ink = rng.randint(8, 35)
    draw.text((12 - bbox[0], 12 - bbox[1]), visual_text, fill=ink, font=font)

    # Mild thickness/blur jitter simulating finger/stylus on touchscreen
    if rng.random() < 0.35:
        canvas = canvas.filter(ImageFilter.MinFilter(3))
    if rng.random() < 0.25:
        canvas = canvas.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.3, 0.8)))

    # Small rotation
    angle = rng.uniform(-3.0, 3.0)
    canvas = canvas.rotate(angle, resample=Image.Resampling.BILINEAR, expand=True, fillcolor=255)

    # Slight background noise
    arr = np.asarray(canvas, dtype=np.float32)
    noise = rng.uniform(0.0, 3.0)
    if noise > 0:
        arr = np.clip(arr + np.random.default_rng(rng.randint(0, 10**9)).normal(0, noise, arr.shape), 0, 255)
    img = Image.fromarray(arr.astype(np.uint8), mode="L")

    w, h = img.size
    new_w = max(16, int(round(w * height / max(1, h))))
    return img.resize((new_w, height), Image.Resampling.BILINEAR)


def generate_synthetic(
    out_dir: Path,
    count: int = 500,
    seed: int = 42,
    height: int = 64,
    lang_mode: str = "ar",
    vocab_path: Path | None = None,
    allow_unshaped: bool = False,
) -> dict:
    rng = random.Random(seed)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    fonts = _find_fonts()

    ar_pool = list(dict.fromkeys(DEFAULT_AR_WORDS + _load_wasel_vocab(vocab_path)))

    rows = []
    for i in range(1, count + 1):
        if lang_mode == "ar":
            lang = "ar"
            if rng.random() < 0.25:
                # 2-word Arabic phrase
                text = f"{rng.choice(ar_pool[:40])} {rng.choice(ar_pool[:40])}"
            else:
                text = rng.choice(ar_pool)
        elif lang_mode == "en":
            lang = "en"
            text = rng.choice(DEFAULT_EN_WORDS)
        else:
            r = rng.random()
            if r < 0.65:
                lang = "ar"
                text = rng.choice(ar_pool)
            elif r < 0.90:
                lang = "en"
                text = rng.choice(DEFAULT_EN_WORDS)
            else:
                lang = "mixed"
                text = f"{rng.choice(ar_pool[:20])} {rng.choice(DEFAULT_EN_WORDS[:12])}"
        text = unicodedata.normalize("NFC", text)
        sample_id = f"synth_{i:05d}"
        img = render_touch_sample(text, fonts, rng, height=height, allow_unshaped=allow_unshaped)
        rel_path = f"images/{sample_id}.png"
        img.save(out_dir / rel_path)
        rows.append({
            "sample_id": sample_id,
            "writer_id": "synthetic",
            "language": lang,
            "writing_unit": "sentence" if " " in text else ("letter" if len(text) == 1 else "word"),
            "ground_truth": text,
            "image_path": rel_path,
        })

    csv_path = out_dir / "synthetic_labels.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "writer_id", "language", "writing_unit", "ground_truth", "image_path"])
        w.writeheader()
        w.writerows(rows)

    return {"generated": count, "lang_mode": lang_mode, "vocab_size": len(ar_pool), "fonts_found": len(fonts), "out_dir": str(out_dir), "labels_csv": str(csv_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Arabic/English touchscreen handwriting images.")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "dataset" / "synthetic")
    parser.add_argument("--count", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--lang", type=str, default="ar", choices=["ar", "en", "mixed"])
    parser.add_argument("--vocab", type=Path, default=Path(__file__).resolve().parent.parent / "touch_app" / "vocab_registry.json")
    parser.add_argument("--allow-unshaped", action="store_true")
    args = parser.parse_args()
    print(json.dumps(generate_synthetic(args.out, args.count, args.seed, args.height, args.lang, args.vocab, args.allow_unshaped), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
