"""Prepare Wasel AI dual-modality handwriting dataset from touch_app/captures/.

Rules enforced:
  - Never modifies or deletes original files in touch_app/captures/.
  - Preserves raw stroke coordinates untouched in dataset/raw/strokes/.
  - Computes derived trajectory features into dataset/processed/trajectories/.
  - Performs strict writer-independent splitting across train/validation/test.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import unicodedata
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageOps


LABEL_FIELDS = [
    "sample_id",
    "writer_id",
    "language",
    "writing_unit",
    "ground_truth",
    "image_path",
    "strokes_path",
    "processed_image_path",
    "trajectory_path",
    "timestamp",
    "device_type",
    "writing_mode",
    "session_id",
    "num_strokes",
    "num_points",
]


def ensure_dirs(out_dir: Path) -> Dict[str, Path]:
    dirs = {
        "raw_images": out_dir / "raw" / "images",
        "raw_strokes": out_dir / "raw" / "strokes",
        "raw_metadata": out_dir / "raw" / "metadata",
        "proc_images": out_dir / "processed" / "images",
        "proc_traj": out_dir / "processed" / "trajectories",
        "splits": out_dir / "splits",
        "annotations": out_dir / "annotations",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def preprocess_line_image(
    src_png: Path,
    dst_png: Path,
    height: int = 64,
    pad_px: int = 16,
    threshold: int = 230,
) -> None:
    """Convert PNG to clean grayscale line image preserving Arabic dots."""
    img = Image.open(src_png)
    if img.mode in ("RGBA", "LA"):
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.alpha_composite(img)
        img = bg.convert("L")
    else:
        img = img.convert("L")

    arr = np.asarray(img, dtype=np.uint8)
    ys, xs = np.where(arr < threshold)
    if len(xs) > 0:
        # Use generous vertical padding so dots/hamzas & KHATT-like proportions are preserved
        y0 = max(0, int(ys.min()) - pad_px)
        y1 = min(arr.shape[0], int(ys.max()) + pad_px + 1)
        x0 = max(0, int(xs.min()) - pad_px)
        x1 = min(arr.shape[1], int(xs.max()) + pad_px + 1)
        img = Image.fromarray(arr[y0:y1, x0:x1], mode="L")

    img = ImageOps.autocontrast(img, cutoff=0)
    w, h = img.size
    new_w = max(16, int(round(w * height / max(1, h))))
    resized = img.resize((new_w, height), Image.Resampling.BILINEAR)
    resized.save(dst_png)


def extract_trajectory_features(strokes_payload: dict) -> np.ndarray:
    """Compute (N, 11) float32 derived feature array while keeping raw JSON untouched.

    Columns:
      [x_norm, y_norm, dx, dy, dt, vx, vy, ax, ay, pen_lift, stroke_start]
    """
    strokes = strokes_payload.get("strokes", [])
    flat: List[Tuple[float, float, float, float, float]] = []
    for s in strokes:
        pts = s.get("points", [])
        for i, pt in enumerate(pts):
            x = float(pt["x"])
            y = float(pt["y"])
            t = float(pt.get("t", 0.0)) / 1000.0  # seconds
            pen_lift = 1.0 if (i == len(pts) - 1 or pt.get("state") == "pen_up") else 0.0
            stroke_start = 1.0 if (i == 0 or pt.get("state") == "pen_down") else 0.0
            flat.append((x, y, t, pen_lift, stroke_start))

    if not flat:
        return np.zeros((0, 11), dtype=np.float32)

    arr = np.asarray(flat, dtype=np.float32)
    xs, ys, ts = arr[:, 0], arr[:, 1], arr[:, 2]
    pen_lift, stroke_start = arr[:, 3], arr[:, 4]

    # Aspect-preserving normalization centered at 0
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    scale = max(x_max - x_min, y_max - y_min, 1.0)
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    x_norm = (xs - cx) / scale
    y_norm = (ys - cy) / scale

    n = len(flat)
    dx = np.zeros(n, dtype=np.float32)
    dy = np.zeros(n, dtype=np.float32)
    dt = np.zeros(n, dtype=np.float32)
    vx = np.zeros(n, dtype=np.float32)
    vy = np.zeros(n, dtype=np.float32)
    ax = np.zeros(n, dtype=np.float32)
    ay = np.zeros(n, dtype=np.float32)

    if n > 1:
        dx[1:] = x_norm[1:] - x_norm[:-1]
        dy[1:] = y_norm[1:] - y_norm[:-1]
        dt[1:] = np.maximum(ts[1:] - ts[:-1], 0.0)
        valid_dt = dt[1:] > 1e-4
        vx[1:] = np.where(valid_dt, dx[1:] / np.where(valid_dt, dt[1:], 1.0), 0.0)
        vy[1:] = np.where(valid_dt, dy[1:] / np.where(valid_dt, dt[1:], 1.0), 0.0)
        # Clip extreme velocity spikes caused by noisy touch timestamps
        vx = np.clip(vx, -50.0, 50.0)
        vy = np.clip(vy, -50.0, 50.0)
    if n > 2:
        ax[2:] = np.where(dt[2:] > 1e-4, (vx[2:] - vx[1:-1]) / np.where(dt[2:] > 1e-4, dt[2:], 1.0), 0.0)
        ay[2:] = np.where(dt[2:] > 1e-4, (vy[2:] - vy[1:-1]) / np.where(dt[2:] > 1e-4, dt[2:], 1.0), 0.0)
        ax = np.clip(ax, -200.0, 200.0)
        ay = np.clip(ay, -200.0, 200.0)

    feats = np.stack([x_norm, y_norm, dx, dy, dt, vx, vy, ax, ay, pen_lift, stroke_start], axis=-1)
    return feats.astype(np.float32)


def writer_independent_split(
    rows: List[Dict[str, object]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[List[dict], List[dict], List[dict]]:
    """Split samples strictly by writer_id so no writer leaks across splits."""
    writers = sorted({str(r["writer_id"]) for r in rows})
    rng = random.Random(seed)
    rng.shuffle(writers)

    if len(writers) <= 1:
        # Cannot split writer-independently with <=1 writer; place in train and warn caller.
        return list(rows), [], []
    if len(writers) == 2:
        train_w = {writers[0]}
        val_w = set()
        test_w = {writers[1]}
    else:
        n_train = max(1, int(round(len(writers) * train_ratio)))
        n_val = max(1, int(round(len(writers) * val_ratio)))
        if n_train + n_val >= len(writers):
            n_val = max(1, len(writers) - n_train - 1)
        train_w = set(writers[:n_train])
        val_w = set(writers[n_train:n_train + n_val])
        test_w = set(writers[n_train + n_val:])

    train_rows = [r for r in rows if str(r["writer_id"]) in train_w]
    val_rows = [r for r in rows if str(r["writer_id"]) in val_w]
    test_rows = [r for r in rows if str(r["writer_id"]) in test_w]
    return train_rows, val_rows, test_rows


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABEL_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k, "") for k in LABEL_FIELDS})


def prepare_dataset(
    captures_dir: Path,
    out_dir: Path,
    height: int = 64,
    seed: int = 42,
    include_unlabeled: bool = False,
) -> Dict[str, object]:
    dirs = ensure_dirs(out_dir)
    rows: List[Dict[str, object]] = []
    skipped_unlabeled = 0

    for png_path in sorted(captures_dir.rglob("*.png")):
        unit = png_path.parent.name
        stem = png_path.stem
        meta_path = png_path.with_suffix(".json")
        strokes_path = png_path.with_name(f"{stem}.strokes.json")

        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        sample_id = str(meta.get("sample_id") or f"{unit}_{stem}")
        ground_truth = unicodedata.normalize("NFC", str(meta.get("ground_truth") or meta.get("label") or "").strip())

        if not ground_truth and not include_unlabeled:
            skipped_unlabeled += 1
            continue

        # Copy raw PNG untouched
        raw_img_dst = dirs["raw_images"] / f"{sample_id}.png"
        shutil.copy2(png_path, raw_img_dst)

        # Process grayscale line image
        proc_img_dst = dirs["proc_images"] / f"{sample_id}.png"
        preprocess_line_image(png_path, proc_img_dst, height=height)

        raw_strokes_rel = ""
        traj_rel = ""
        num_strokes = 0
        num_points = 0
        if strokes_path.exists():
            raw_strokes_dst = dirs["raw_strokes"] / f"{sample_id}.strokes.json"
            shutil.copy2(strokes_path, raw_strokes_dst)
            raw_strokes_rel = raw_strokes_dst.relative_to(out_dir).as_posix()

            strokes_payload = json.loads(strokes_path.read_text(encoding="utf-8"))
            num_strokes = len(strokes_payload.get("strokes", []))
            num_points = sum(len(s.get("points", [])) for s in strokes_payload.get("strokes", []))
            feats = extract_trajectory_features(strokes_payload)
            traj_dst = dirs["proc_traj"] / f"{sample_id}.npz"
            np.savez_compressed(traj_dst, features=feats)
            traj_rel = traj_dst.relative_to(out_dir).as_posix()

        raw_meta_dst = dirs["raw_metadata"] / f"{sample_id}.json"
        if meta_path.exists():
            shutil.copy2(meta_path, raw_meta_dst)
        else:
            raw_meta_dst.write_text(json.dumps({"sample_id": sample_id, "writing_unit": unit}, ensure_ascii=False), encoding="utf-8")

        rows.append({
            "sample_id": sample_id,
            "writer_id": str(meta.get("writer_id", "unknown")),
            "language": str(meta.get("language", "ar")),
            "writing_unit": str(meta.get("writing_unit", unit)),
            "ground_truth": ground_truth,
            "image_path": raw_img_dst.relative_to(out_dir).as_posix(),
            "strokes_path": raw_strokes_rel,
            "processed_image_path": proc_img_dst.relative_to(out_dir).as_posix(),
            "trajectory_path": traj_rel,
            "timestamp": str(meta.get("timestamp", "")),
            "device_type": str(meta.get("device_type", "unknown")),
            "writing_mode": str(meta.get("writing_mode", unit)),
            "session_id": str(meta.get("session_id", "")),
            "num_strokes": num_strokes,
            "num_points": num_points,
        })

    write_csv(dirs["annotations"] / "labels.csv", rows)
    train_rows, val_rows, test_rows = writer_independent_split(rows, seed=seed)
    write_csv(dirs["splits"] / "train.csv", train_rows)
    write_csv(dirs["splits"] / "validation.csv", val_rows)
    write_csv(dirs["splits"] / "test.csv", test_rows)

    return {
        "total_included": len(rows),
        "skipped_unlabeled": skipped_unlabeled,
        "writers": sorted({str(r["writer_id"]) for r in rows}),
        "train": len(train_rows),
        "validation": len(val_rows),
        "test": len(test_rows),
        "out_dir": str(out_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Wasel AI dual-modality dataset from touch_app/captures/.")
    parser.add_argument("--captures", type=Path, default=Path(__file__).resolve().parent.parent / "touch_app" / "captures")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent.parent / "dataset")
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--include-unlabeled", action="store_true")
    args = parser.parse_args()
    summary = prepare_dataset(args.captures, args.out, height=args.height, seed=args.seed, include_unlabeled=args.include_unlabeled)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
