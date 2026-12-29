"""Download ARBML/Calliar online Arabic stroke dataset and convert it for Wasel AI Model A.

Outputs:
  - <out>/strokes/<sample_id>.strokes.json   (Wasel AI raw stroke schema)
  - <out>/trajectories/<sample_id>.npz       ((N, 11) float32 features via prepare_dataset.py)
  - <out>/calliar_labels.csv                 (compatible with train_online.py --extra-dir)

IMPORTANT:
  - Strictly for PRETRAINING / AUGMENTATION of Model A (OnlineHTRNet).
  - NEVER writes into locked real writer-independent splits/test.csv!
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dataset_tools"))

from prepare_dataset import extract_trajectory_features  # noqa: E402

CALLIAR_REPO_URL = "https://github.com/ARBML/Calliar.git"
CALLIAR_FIELDS = [
    "sample_id",
    "writer_id",
    "language",
    "writing_unit",
    "ground_truth",
    "strokes_path",
    "trajectory_path",
    "num_strokes",
    "num_points",
    "source",
]


def _clone_calliar(repo_dir: Path) -> Path:
    if (repo_dir / ".git").exists():
        print(f"[Calliar] Using existing clone at {repo_dir}", flush=True)
        return repo_dir
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Calliar] Cloning {CALLIAR_REPO_URL} -> {repo_dir} ...", flush=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", CALLIAR_REPO_URL, str(repo_dir)],
        check=True,
    )
    return repo_dir


def _parse_points(raw_pts: object, start_t_ms: float, dt_ms: float = 16.0) -> Tuple[List[Dict[str, object]], float]:
    """Convert raw Calliar point list into Wasel AI stroke points with synthetic monotonic timestamps."""
    pts: List[Dict[str, object]] = []
    if not isinstance(raw_pts, list) or not raw_pts:
        return pts, start_t_ms

    coords: List[Tuple[float, float]] = []
    for p in raw_pts:
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            try:
                coords.append((float(p[0]), float(p[1])))
            except (TypeError, ValueError):
                continue
        elif isinstance(p, dict) and "x" in p and "y" in p:
            try:
                coords.append((float(p["x"]), float(p["y"])))
            except (TypeError, ValueError):
                continue

    t = start_t_ms
    for i, (x, y) in enumerate(coords):
        if i == 0:
            state = "pen_down"
        elif i == len(coords) - 1:
            state = "pen_up"
        else:
            state = "pen_move"
        pts.append({"x": round(x, 3), "y": round(y, 3), "t": round(t, 2), "state": state})
        t += dt_ms
    return pts, t + dt_ms


def _parse_calliar_json(json_path: Path) -> Optional[Tuple[str, List[Dict[str, object]]]]:
    """Parse a single Calliar annotation JSON file into (ground_truth_text, strokes_list)."""
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except Exception:
        return None

    if not isinstance(data, list) or not data:
        return None

    strokes_out: List[Dict[str, object]] = []
    chars_out: List[str] = []
    t_ms = 0.0
    stroke_id = 0

    for item in data:
        if not isinstance(item, dict) or not item:
            continue

        label: Optional[str] = None
        raw_pts: object = None

        # Format A: {"char": "ا", "points": [[x,y], ...]} (or stroke/label/text keys)
        for lk in ("char", "label", "text", "character", "word"):
            if lk in item and isinstance(item[lk], str):
                label = item[lk]
                break
        for pk in ("points", "stroke", "coords", "coordinates", "path"):
            if pk in item and isinstance(item[pk], list):
                raw_pts = item[pk]
                break

        # Format B (ARBML/Calliar native): single-key dict mapping glyph label -> list of [x, y]
        if label is None and len(item) == 1:
            k, v = next(iter(item.items()))
            if isinstance(k, str) and isinstance(v, list):
                label = k
                raw_pts = v

        if raw_pts is None:
            continue

        pts, t_ms = _parse_points(raw_pts, t_ms)
        if not pts:
            continue

        strokes_out.append({"stroke_id": stroke_id, "points": pts})
        stroke_id += 1
        if label:
            chars_out.append(label)

    if not strokes_out:
        return None

    # Prefer explicit filename stem text if it contains Arabic letters and chars_out is mostly single glyphs
    gt = unicodedata.normalize("NFC", "".join(chars_out).strip())
    if not gt:
        stem = json_path.stem.strip()
        if any("\u0600" <= ch <= "\u06FF" for ch in stem):
            gt = unicodedata.normalize("NFC", stem.replace("_", " "))
    if not gt:
        return None

    return gt, strokes_out


def convert_calliar(
    calliar_dir: Path,
    out_dir: Path,
    max_samples: int = 2500,
) -> Dict[str, object]:
    strokes_dir = out_dir / "strokes"
    traj_dir = out_dir / "trajectories"
    strokes_dir.mkdir(parents=True, exist_ok=True)
    traj_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(calliar_dir.rglob("*.json"))
    print(f"[Calliar] Found {len(json_files)} JSON files under {calliar_dir}", flush=True)

    rows: List[Dict[str, object]] = []
    skipped = 0
    for jf in json_files:
        if len(rows) >= max_samples:
            break
        # Skip package/config metadata jsons
        if jf.name.lower() in {"package.json", "config.json", "metadata.json", "chars.json", "vocab.json"}:
            continue
        parsed = _parse_calliar_json(jf)
        if parsed is None:
            skipped += 1
            continue
        gt, strokes = parsed
        num_points = sum(len(s["points"]) for s in strokes)
        if num_points < 4:
            skipped += 1
            continue

        sample_id = f"calliar_{len(rows):05d}"
        payload = {"sample_id": sample_id, "source": "ARBML/Calliar", "strokes": strokes}
        feats = extract_trajectory_features(payload)
        if feats.shape[0] < 4:
            skipped += 1
            continue

        strokes_path = strokes_dir / f"{sample_id}.strokes.json"
        strokes_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

        traj_path = traj_dir / f"{sample_id}.npz"
        np.savez_compressed(traj_path, features=feats)

        rows.append(
            {
                "sample_id": sample_id,
                "writer_id": "calliar_public",
                "language": "ar",
                "writing_unit": "sentence" if " " in gt else ("letter" if len(gt) == 1 else "word"),
                "ground_truth": gt,
                "strokes_path": strokes_path.relative_to(out_dir).as_posix(),
                "trajectory_path": traj_path.relative_to(out_dir).as_posix(),
                "num_strokes": len(strokes),
                "num_points": num_points,
                "source": "ARBML/Calliar",
            }
        )
        if len(rows) % 250 == 0:
            print(f"[Calliar] Converted {len(rows)}/{max_samples} samples ...", flush=True)

    csv_path = out_dir / "calliar_labels.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CALLIAR_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "converted": len(rows),
        "skipped": skipped,
        "out_dir": str(out_dir),
        "labels_csv": str(csv_path),
    }
    print(f"[Calliar] Done: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch & convert ARBML/Calliar into Wasel AI online trajectory format.")
    parser.add_argument("--calliar-repo", type=Path, default=Path("dataset/_calliar_repo"), help="Local clone destination or existing Calliar repo path")
    parser.add_argument("--out", type=Path, default=Path("dataset/calliar"), help="Output directory for strokes, npz trajectories, and calliar_labels.csv")
    parser.add_argument("--max-samples", type=int, default=2500)
    args = parser.parse_args()

    repo_dir = _clone_calliar(args.calliar_repo)
    convert_calliar(repo_dir, args.out, max_samples=args.max_samples)


if __name__ == "__main__":
    main()
