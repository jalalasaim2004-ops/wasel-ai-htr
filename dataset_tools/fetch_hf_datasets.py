"""Download and merge public Arabic handwriting datasets from Hugging Face for Model B pretraining.

IMPORTANT:
  - Strictly for PRETRAINING / AUGMENTATION of Model B (Image Lite-CRNN + CTC).
  - NEVER mixes public datasets into locked real writer-independent test.csv!
  - Designed to run quickly on Google Colab T4 (`pip install datasets pillow`).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image

BEST_AR_PRESET: List[Dict[str, object]] = [
    {"repo": "johnlockejrr/KHATT_v1.0_dataset", "split": "train", "max_samples": 4000, "tag": "khatt"},
    {"repo": "OmarMDiab/Egyptian-Handwriting-Dataset", "split": "train", "max_samples": 2500, "tag": "egypt"},
    {
        "repo": "amjad-awad/Arabic-Handwritten-Text-Recognition-Dataset",
        "split": "train",
        "max_samples": 1500,
        "tag": "muharaf",
    },
]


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


def export_hf_dataset(
    repo_id: str,
    split: str,
    out_dir: Path,
    max_samples: int,
    height: int = 64,
    tag: str = "hf",
    append: bool = False,
) -> int:
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("Install Hugging Face datasets first: pip install datasets") from exc

    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "synthetic_labels.csv"  # compatible with train_image.py --synthetic-dir

    print(f"[HF] Streaming {repo_id} (split={split}, max={max_samples}) ...", flush=True)
    ds = load_dataset(repo_id, split=split, streaming=True)

    write_header = not (append and csv_path.exists() and csv_path.stat().st_size > 0)
    mode = "a" if not write_header else "w"
    default_fieldnames = ["sample_id", "writer_id", "language", "writing_unit", "ground_truth", "image_path", "source"]
    if not write_header:
        with csv_path.open("r", encoding="utf-8") as rf:
            header_line = csv.reader(rf)
            existing_cols = next(header_line, default_fieldnames)
        fieldnames = existing_cols if existing_cols else default_fieldnames
    else:
        fieldnames = default_fieldnames

    saved = 0
    with csv_path.open(mode, encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if write_header:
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
            sample_id = f"{tag}_{saved:06d}"
            rel = f"images/{sample_id}.png"
            gray.save(out_dir / rel)
            writer.writerow(
                {
                    "sample_id": sample_id,
                    "writer_id": f"hf_{tag}",
                    "language": "ar",
                    "writing_unit": "sentence" if " " in text else ("letter" if len(text) == 1 else "word"),
                    "ground_truth": text,
                    "image_path": rel,
                    "source": repo_id,
                }
            )
            saved += 1
            if saved % 500 == 0:
                print(f"[HF:{tag}] Saved {saved}/{max_samples} samples", flush=True)

    print(f"[HF:{tag}] Done! Saved {saved} samples from {repo_id} -> {out_dir}", flush=True)
    return saved


def export_preset_best_ar(out_dir: Path, height: int = 64, append_initial: bool = False) -> Dict[str, int]:
    """Download and merge KHATT + Egyptian Handwriting + Muharaf into a single synthetic_labels.csv."""
    summary: Dict[str, int] = {}
    first = not append_initial
    for entry in BEST_AR_PRESET:
        repo = str(entry["repo"])
        split = str(entry["split"])
        max_samples = int(entry["max_samples"])
        tag = str(entry["tag"])
        try:
            count = export_hf_dataset(
                repo_id=repo,
                split=split,
                out_dir=out_dir,
                max_samples=max_samples,
                height=height,
                tag=tag,
                append=(not first),
            )
            summary[repo] = count
            first = False
        except Exception as exc:
            print(f"[HF:{tag}] WARNING: Skipping {repo} due to error: {exc}", flush=True)
            summary[repo] = 0

    total = sum(summary.values())
    print(f"[HF] Preset best_ar finished. Total merged samples: {total} | Details: {summary}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & merge public Arabic handwriting datasets from Hugging Face.")
    parser.add_argument("--preset", choices=["best_ar"], default=None, help="Download & merge curated Arabic preset")
    parser.add_argument("--repo", default="johnlockejrr/KHATT_v1.0_dataset", help="HF dataset repo id (single mode)")
    parser.add_argument("--split", default="train")
    parser.add_argument("--max-samples", type=int, default=3000)
    parser.add_argument("--out", type=Path, default=Path("dataset/public_hf"))
    parser.add_argument(
        "--merge-into",
        type=Path,
        default=None,
        help="Optional target dir (e.g. dataset/synthetic) to append into its synthetic_labels.csv",
    )
    parser.add_argument("--height", type=int, default=64)
    args = parser.parse_args()

    target_dir = args.merge_into if args.merge_into is not None else args.out
    append = args.merge_into is not None

    if args.preset == "best_ar":
        export_preset_best_ar(target_dir, height=args.height, append_initial=append)
    else:
        tag = args.repo.split("/")[-1].lower().replace(".", "_")[:20]
        export_hf_dataset(
            args.repo,
            args.split,
            target_dir,
            args.max_samples,
            height=args.height,
            tag=tag,
            append=append,
        )


if __name__ == "__main__":
    main()
