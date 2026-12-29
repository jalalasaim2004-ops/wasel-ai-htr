"""Automated model development, export, testing, and selection pipeline for Wasel AI.

Modes:
  - benchmark : Evaluate baseline + exported ONNX models on real captures/test split,
                enforce quality gates, and write leaderboard.json / leaderboard.md.
                (Runs locally offline with only onnxruntime + Pillow + NumPy.)
  - prepare   : Run dataset_tools/prepare_dataset.py and verify zero writer leakage.
  - full      : Full AutoML loop (requires PyTorch + onnx + arabic-reshaper + python-bidi;
                recommended on Google Colab T4):
                  1. Generate synthetic pretraining images (never mixed into test.csv)
                  2. Prepare dataset + leakage check
                  3. Train configured Model B (image) & Model A (online) variants
                  4. Export each checkpoint to FP32 + INT8 dynamic ONNX
                  5. Benchmark & apply quality gates
                  6. Promote best passing model into automl/winner/
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "htr_benchmark"))
sys.path.insert(0, str(ROOT / "htr_benchmark" / "hr_ref"))

from evaluate_fair import EvalRecord, compute_metrics  # noqa: E402


def _load_config(config_path: Path) -> Dict[str, Any]:
    return json.loads(config_path.read_text(encoding="utf-8"))


def _run(cmd: List[str], cwd: Path = ROOT) -> None:
    print(f"[AutoML] Running: {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd))
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit {proc.returncode}): {' '.join(cmd)}")


def _check_writer_leakage(splits_dir: Path) -> Dict[str, Any]:
    writers: Dict[str, set] = {}
    counts: Dict[str, int] = {}
    for split in ("train", "validation", "test"):
        p = splits_dir / f"{split}.csv"
        if not p.exists():
            writers[split] = set()
            counts[split] = 0
            continue
        with p.open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        counts[split] = len(rows)
        writers[split] = {r.get("writer_id", "").strip() for r in rows if r.get("writer_id", "").strip()}

    overlap_tr_va = sorted(writers["train"] & writers["validation"])
    overlap_tr_te = sorted(writers["train"] & writers["test"])
    overlap_va_te = sorted(writers["validation"] & writers["test"])
    ok = not (overlap_tr_va or overlap_tr_te or overlap_va_te)
    return {
        "leak_free": ok,
        "counts": counts,
        "overlap_train_val": overlap_tr_va,
        "overlap_train_test": overlap_tr_te,
        "overlap_val_test": overlap_va_te,
    }


def _load_eval_samples(cfg: Dict[str, Any]) -> List[Dict[str, str]]:
    """Prefer locked dataset/splits/test.csv if populated; otherwise fall back to labeled touch_app/captures."""
    test_csv = ROOT / cfg["paths"]["dataset_dir"] / "splits" / "test.csv"
    samples: List[Dict[str, str]] = []
    if test_csv.exists():
        dataset_root = ROOT / cfg["paths"]["dataset_dir"]
        with test_csv.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rel = (row.get("processed_image_path") or row.get("image_path") or "").strip()
                gt = (row.get("ground_truth") or "").strip()
                img_path = dataset_root / rel
                if rel and gt and img_path.exists():
                    samples.append(
                        {
                            "sample_id": row.get("sample_id", rel),
                            "language": row.get("language", "ar"),
                            "writing_unit": row.get("writing_unit", "word"),
                            "ground_truth": gt,
                            "image_path": str(img_path),
                            "source": "locked_test_csv",
                        }
                    )
    if samples:
        return samples

    captures_dir = ROOT / cfg["paths"]["captures_dir"]
    overrides: Dict[str, str] = cfg.get("ground_truth_overrides", {})
    for png in sorted(captures_dir.rglob("*.png")):
        rel = png.relative_to(captures_dir).as_posix()
        gt = ""
        unit = png.parent.name if png.parent != captures_dir else "word"
        lang = "ar"
        meta_json = png.with_suffix(".json")
        if meta_json.exists():
            try:
                m = json.loads(meta_json.read_text(encoding="utf-8"))
                gt = str(m.get("label") or m.get("ground_truth") or "").strip()
                unit = str(m.get("writing_unit") or unit)
                lang = str(m.get("language") or lang)
            except Exception:
                pass
        if not gt:
            gt = overrides.get(rel, "").strip()
        if gt:
            samples.append(
                {
                    "sample_id": rel,
                    "language": lang,
                    "writing_unit": unit,
                    "ground_truth": gt,
                    "image_path": str(png),
                    "source": "captures_pilot",
                }
            )
    return samples


def _tight_crop(img, pad_px: int = 16, threshold: int = 230):
    import numpy as np

    gray = np.asarray(img.convert("L"))
    ys, xs = np.where(gray < threshold)
    if len(xs) == 0:
        return img
    y0 = max(0, int(ys.min()) - pad_px)
    y1 = min(gray.shape[0], int(ys.max()) + pad_px + 1)
    x0 = max(0, int(xs.min()) - pad_px)
    x1 = min(gray.shape[1], int(xs.max()) + pad_px + 1)
    return img.crop((x0, y0, x1, y1))


def _eval_baseline_onnx(name: str, onnx_path: Path, meta_path: Path, samples: List[Dict[str, str]], crop: bool = True) -> Dict[str, Any]:
    import numpy as np
    import onnxruntime as ort
    from PIL import Image
    from charset import Charset
    from preprocess import pad_width, preprocess
    from text import from_output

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
    size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 3)

    # Warmup
    dummy = pad_width(preprocess(Image.new("RGB", (200, height), "white"), height=height, rtl=rtl))[None, None]
    session.run(None, {input_name: dummy})

    records: List[EvalRecord] = []
    details: List[Dict[str, Any]] = []
    for s in samples:
        img = Image.open(s["image_path"])
        if img.mode in ("RGBA", "LA"):
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            bg.alpha_composite(img)
            img = bg.convert("RGB")
        else:
            img = img.convert("RGB")
        if crop:
            img = _tight_crop(img)

        t0 = time.perf_counter()
        x = pad_width(preprocess(img, height=height, rtl=rtl))[None, None]
        logits = session.run(None, {input_name: x})[0][0]
        ids = logits.argmax(-1)
        pred = from_output(charset.decode_greedy(ids), script)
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
        details.append({"sample_id": s["sample_id"], "gt": s["ground_truth"], "pred": pred, "latency_ms": round(ms, 2)})

    metrics = compute_metrics(records, model_size_mb=size_mb)
    overall = metrics.get("overall", metrics)
    return {
        "name": f"{name}_{'crop' if crop else 'raw'}",
        "kind": "baseline_onnx",
        "onnx_path": str(onnx_path),
        "size_mb": size_mb,
        "metrics": overall,
        "details": details,
        "source": samples[0]["source"] if samples else "none",
    }


def _eval_wasel_image_onnx(name: str, onnx_path: Path, meta_path: Path, samples: List[Dict[str, str]]) -> Dict[str, Any]:
    import numpy as np
    import onnxruntime as ort
    from PIL import Image

    sidecar = json.loads(meta_path.read_text(encoding="utf-8"))
    chars: List[str] = sidecar["charset"]
    height = int(sidecar.get("height", 64))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 3)

    def _decode(ids: np.ndarray) -> str:
        out: List[str] = []
        prev = 0
        for i in ids.tolist():
            if i != 0 and i != prev and i < len(chars):
                out.append(chars[i])
            prev = i
        return "".join(out)

    # Warmup
    session.run(None, {input_name: np.zeros((1, 1, height, 256), dtype=np.float32)})

    records: List[EvalRecord] = []
    details: List[Dict[str, Any]] = []
    for s in samples:
        img = Image.open(s["image_path"])
        if img.mode in ("RGBA", "LA"):
            bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
            bg.alpha_composite(img)
            img = bg.convert("L")
        else:
            img = img.convert("L")
        img = _tight_crop(img)

        t0 = time.perf_counter()
        w, h = img.size
        new_w = max(16, min(1024, int(round(w * height / max(1, h)))))
        pad_w = -(-new_w // 4) * 4
        img_r = img.resize((new_w, height), Image.Resampling.BILINEAR)
        arr = 1.0 - np.asarray(img_r, dtype=np.float32) / 255.0
        x = np.zeros((1, 1, height, pad_w), dtype=np.float32)
        x[0, 0, :, :new_w] = arr
        logits = session.run(None, {input_name: x})[0][0]
        pred = _decode(logits.argmax(-1))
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
        details.append({"sample_id": s["sample_id"], "gt": s["ground_truth"], "pred": pred, "latency_ms": round(ms, 2)})

    metrics = compute_metrics(records, model_size_mb=size_mb)
    overall = metrics.get("overall", metrics)
    return {
        "name": name,
        "kind": "wasel_image_onnx",
        "onnx_path": str(onnx_path),
        "size_mb": size_mb,
        "metrics": overall,
        "details": details,
        "source": samples[0]["source"] if samples else "none",
    }


def _check_gate(entry: Dict[str, Any], gate: Dict[str, Any], best_baseline_cer: Optional[float]) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    m = entry.get("metrics", {})
    size_mb = float(entry.get("size_mb", 0.0))
    lat_p95 = float(m.get("latency_ms_p95") or 0.0)
    cer = float(m.get("cer") if m.get("cer") is not None else 1.0)

    if size_mb > float(gate["max_model_size_mb"]):
        reasons.append(f"size {size_mb:.2f} MB > {gate['max_model_size_mb']} MB")
    if lat_p95 > float(gate["max_p95_latency_ms"]):
        reasons.append(f"p95 latency {lat_p95:.1f} ms > {gate['max_p95_latency_ms']} ms")
    if entry["kind"] != "baseline_onnx" and gate.get("require_better_than_baseline_cer") and best_baseline_cer is not None:
        if cer >= best_baseline_cer:
            reasons.append(f"CER {cer:.2%} >= baseline {best_baseline_cer:.2%}")
    return (len(reasons) == 0), reasons


def _write_reports(cfg: Dict[str, Any], results: List[Dict[str, Any]], samples: List[Dict[str, str]], leakage: Dict[str, Any]) -> Dict[str, Any]:
    reports_dir = ROOT / cfg["paths"]["reports_dir"]
    reports_dir.mkdir(parents=True, exist_ok=True)
    gate = cfg["quality_gate"]

    baseline_cers = [
        float(r["metrics"]["cer"])
        for r in results
        if r["kind"] == "baseline_onnx" and r["metrics"].get("cer") is not None
    ]
    best_baseline_cer = min(baseline_cers) if baseline_cers else None

    for r in results:
        passed, reasons = _check_gate(r, gate, best_baseline_cer)
        r["gate_passed"] = passed
        r["gate_notes"] = reasons

    ranked = sorted(
        results,
        key=lambda r: (
            float(r["metrics"].get("cer", 9.99)),
            float(r["metrics"].get("latency_ms_p95", 9999.0)),
            float(r.get("size_mb", 999.0)),
        ),
    )

    winner = next((r for r in ranked if r["gate_passed"]), ranked[0] if ranked else None)
    now = datetime.now(timezone.utc).isoformat()
    payload = {
        "timestamp_utc": now,
        "eval_source": samples[0]["source"] if samples else "none",
        "num_eval_samples": len(samples),
        "leakage_check": leakage,
        "quality_gate": gate,
        "best_baseline_cer": best_baseline_cer,
        "winner": winner["name"] if winner else None,
        "results": ranked,
    }

    (reports_dir / "leaderboard.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    with (reports_dir / "history.jsonl").open("a", encoding="utf-8") as hf:
        hf.write(json.dumps({"timestamp_utc": now, "winner": payload["winner"], "num_samples": len(samples), "best_cer": ranked[0]["metrics"].get("cer") if ranked else None}, ensure_ascii=False) + "\n")

    lines = [
        "# Wasel AI — AutoML Leaderboard",
        "",
        f"- **Timestamp (UTC):** `{now}`",
        f"- **Evaluation Source:** `{payload['eval_source']}` (`n={len(samples)}`)",
        f"- **Writer Leakage Free:** `{leakage.get('leak_free')}`",
        f"- **Winner:** `{payload['winner']}`",
        "",
        "| Rank | Model | Kind | Size (MB) | CER | WER | Exact Match | Latency p50/p95 (ms) | Gate |",
        "|---:|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for idx, r in enumerate(ranked, 1):
        m = r["metrics"]
        cer = f"{m.get('cer', 0.0):.2%}"
        wer = f"{m.get('wer', 0.0):.2%}"
        em = f"{m.get('exact_match', 0.0):.2%}"
        lat = f"{m.get('latency_ms_p50', 0.0):.1f} / {m.get('latency_ms_p95', 0.0):.1f}"
        status = "PASS" if r["gate_passed"] else "FAIL (" + "; ".join(r["gate_notes"]) + ")"
        lines.append(f"| {idx} | `{r['name']}` | `{r['kind']}` | {r['size_mb']:.2f} | {cer} | {wer} | {em} | {lat} | {status} |")

    (reports_dir / "leaderboard.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    return payload


def cmd_benchmark(cfg: Dict[str, Any]) -> Dict[str, Any]:
    samples = _load_eval_samples(cfg)
    if not samples:
        raise RuntimeError("No labeled evaluation samples found in dataset/splits/test.csv or touch_app/captures/.")

    splits_dir = ROOT / cfg["paths"]["dataset_dir"] / "splits"
    leakage = _check_writer_leakage(splits_dir)
    results: List[Dict[str, Any]] = []

    base_dir = ROOT / cfg["paths"]["baseline_models_dir"]
    for b in cfg.get("baseline_models", []):
        onnx_p = base_dir / b["file"]
        meta_p = base_dir / b["meta"]
        if onnx_p.exists() and meta_p.exists():
            results.append(_eval_baseline_onnx(b["name"], onnx_p, meta_p, samples, crop=True))
            results.append(_eval_baseline_onnx(b["name"], onnx_p, meta_p, samples, crop=False))

    ppocr_dir = base_dir / "ppocrv5_arabic"
    if (ppocr_dir / "inference.onnx").exists() and (ppocr_dir / "inference.yml").exists():
        from ppocr_eval import evaluate_ppocr

        for crop in (True, False):
            for rev in (True, False):
                results.append(evaluate_ppocr(ppocr_dir, samples, _tight_crop, crop=crop, reverse_rtl=rev))

    exported_dir = ROOT / cfg["paths"]["exported_dir"]
    if exported_dir.exists():
        for meta_p in sorted(exported_dir.rglob("image_meta.json")):
            for cand in sorted(meta_p.parent.glob("image_*.onnx")):
                exp_name = f"{meta_p.parent.name}_{cand.stem}"
                results.append(_eval_wasel_image_onnx(exp_name, cand, meta_p, samples))

    return _write_reports(cfg, results, samples, leakage)


def cmd_prepare(cfg: Dict[str, Any]) -> Dict[str, Any]:
    _run([sys.executable, "-X", "utf8", "dataset_tools/prepare_dataset.py"])
    splits_dir = ROOT / cfg["paths"]["dataset_dir"] / "splits"
    leakage = _check_writer_leakage(splits_dir)
    print("[AutoML] Leakage check:", json.dumps(leakage, ensure_ascii=False))
    if not leakage["leak_free"]:
        raise RuntimeError(f"Writer leakage detected! {leakage}")
    return leakage


def cmd_full(cfg: Dict[str, Any]) -> None:
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required for --mode full. Run this on Google Colab T4 using automl/wasel_automl_colab.ipynb "
            "(or install torch/onnx/arabic-reshaper/python-bidi locally)."
        ) from exc

    syn_cfg = cfg.get("synthetic", {})
    syn_dir = ROOT / cfg["paths"]["synthetic_dir"]
    if syn_cfg.get("enabled") and not (syn_dir / "synthetic_labels.csv").exists():
        _run(
            [
                sys.executable,
                "dataset_tools/generate_synthetic.py",
                "--lang",
                str(syn_cfg.get("lang", "ar")),
                "--count",
                str(syn_cfg.get("count", 4000)),
                "--vocab",
                cfg["paths"]["vocab_path"],
                "--out",
                cfg["paths"]["synthetic_dir"],
                "--seed",
                str(syn_cfg.get("seed", 42)),
            ]
        )

    cmd_prepare(cfg)

    runs_dir = ROOT / cfg["paths"]["runs_dir"]
    exported_dir = ROOT / cfg["paths"]["exported_dir"]

    for exp in cfg.get("image_experiments", []):
        out_run = runs_dir / exp["name"]
        out_exp = exported_dir / exp["name"]
        _run(
            [
                sys.executable,
                "training/train_image.py",
                "--dataset",
                cfg["paths"]["dataset_dir"],
                "--synthetic-dir",
                cfg["paths"]["synthetic_dir"],
                "--seq",
                str(exp["seq"]),
                "--epochs",
                str(exp["epochs"]),
                "--batch-size",
                str(exp["batch_size"]),
                "--seed",
                str(exp.get("seed", 42)),
                "--out",
                str(out_run),
            ]
        )
        ckpt = out_run / "best_image.pt"
        if ckpt.exists():
            _run([sys.executable, "training/export_onnx.py", str(ckpt), "--out", str(out_exp)])

    calliar_dir = ROOT / cfg["paths"]["dataset_dir"] / "calliar"
    for exp in cfg.get("online_experiments", []):
        out_run = runs_dir / exp["name"]
        out_exp = exported_dir / exp["name"]
        cmd = [
            sys.executable,
            "training/train_online.py",
            "--dataset",
            cfg["paths"]["dataset_dir"],
            "--target-len",
            str(exp["target_len"]),
            "--epochs",
            str(exp["epochs"]),
            "--batch-size",
            str(exp["batch_size"]),
            "--seed",
            str(exp.get("seed", 42)),
            "--out",
            str(out_run),
        ]
        if (calliar_dir / "calliar_labels.csv").exists():
            cmd.extend(["--extra-dir", str(calliar_dir)])
        _run(cmd)
        ckpt = out_run / "best_online.pt"
        if ckpt.exists():
            _run([sys.executable, "training/export_onnx.py", str(ckpt), "--out", str(out_exp)])

    payload = cmd_benchmark(cfg)
    winner_name = payload.get("winner")
    if winner_name:
        winner_row = next((r for r in payload["results"] if r["name"] == winner_name), None)
        if winner_row and winner_row["kind"] != "baseline_onnx" and winner_row["gate_passed"]:
            winner_dir = ROOT / cfg["paths"]["winner_dir"]
            winner_dir.mkdir(parents=True, exist_ok=True)
            src = Path(winner_row["onnx_path"])
            shutil.copy2(src, winner_dir / src.name)
            meta_src = src.parent / "image_meta.json"
            if meta_src.exists():
                shutil.copy2(meta_src, winner_dir / meta_src.name)
            print(f"[AutoML] Promoted winning model to {winner_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Wasel AI AutoML pipeline.")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    parser.add_argument("--mode", choices=["benchmark", "prepare", "full"], default="benchmark")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    if args.mode == "benchmark":
        cmd_benchmark(cfg)
    elif args.mode == "prepare":
        cmd_prepare(cfg)
    elif args.mode == "full":
        cmd_full(cfg)


if __name__ == "__main__":
    main()
