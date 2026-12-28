"""Download public Arabic handwriting line datasets from Hugging Face for Model B pretraining.

IMPORTANT:
  - Strictly for PRETRAINING / AUGMENTATION of Model B (Image Lite-CRNN + CTC).
  - NEVER mixes public datasets into locked real writer-independent test.csv!
  - Designed to run quickly on Google Colab T4 (`pip install datasets pillow`).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable, Tuple

from PIL import Image


def _extract_image_and_text(row: dict) -> Tuple[Image.Image | None, str]:
    img = None
    for k in ("image", "img", "line_image", "png"):
        if k in row and row[k] is not None:
            img = row[k]
            break
    text = ""
    for k in ("text", "label", "ground_truth", "transcription", "gt", "sentence"):
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            text = v.strip()
            break
    return img, text


def export_hf_dataset(repo_id: str, split: str, out_dir: Path, max_samples: int, height: int = 64) -> int:
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Install Hugging Face datasets first: pip install datasets") from exc

    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "synthetic_labels.csv"  # compatible with train_image.py --synthetic-dir

    print(f"[HF] Streaming {repo_id} (split={split}, max={max_samples}) ...")
    ds = load_dataset(repo_id, split=split, streaming=True)

    saved = 0
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_path", "ground_truth", "source"])
        writer.writeheader()
        for row in ds:
            if saved >= max_samples:
                break
            img, text = _extract_image_and_text(row)
            if img is None or not text:
                continue
            if not isinstance(img, Image.Image):
                continue
            gray = img.convert("L")
            w, h = gray.size
            new_w = max(16, min(1024, int(round(w * height / max(1, h)))))
            gray = gray.resize((new_w, height), Image.Resampling.BILINEAR)
            rel = f"images/hf_{saved:06d}.png"
            gray.save(out_dir / rel)
            writer.writerow({"image_path": rel, "ground_truth": text, "source": repo_id})
            saved += 1
            if saved % 500 == 0:
                print(f"[HF] Saved {saved}/{max_samples} samples", flush=True)

    print(f"[HF] Done! Saved {saved} samples to {out_dir}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch public Arabic handwriting dataset from Hugging Face.")
    parser.add_argument("--repo", default="johnlockejrr/KHATT_v1.0_dataset", help="HF dataset repo id")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-samples", type=int, default=3000)
    parser.add_argument("--out", type=Path, default=Path("dataset/public_hf"))
    parser.add_argument("--height", type=int, default=64)
    args = parser.parse_args()
    export_hf_dataset(args.repo, args.split, args.out, args.max_samples, args.height)


if __name__ == "__main__":
    main()
