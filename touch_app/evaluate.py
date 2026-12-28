"""Wasel AI Phase 5 — Evaluation Suite & Ablation Study (Python Standard Library only).

Computes all required metrics cleanly while keeping synthetic and real evaluations strictly separated:
  - CER (Character Error Rate)
  - WER (Word Error Rate)
  - Top-1 Accuracy & Top-3 Accuracy
  - Correction Precision & Correction Recall
  - False Correction Rate (valid inputs wrongly modified)
  - Abstention Rate
  - Latency (mean & P95 in milliseconds)

Runs a 3-way ablation on any JSONL evaluation file:
  1. Raw input (no NLP correction)
  2. Phase 2 only (ArabicCandidateGenerator: Trie + Confusion-Weighted Edit Distance)
  3. Phase 3 (ArabicContextReranker: context + dialect consistency + Abstention)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from candidate_generation import ArabicCandidateGenerator, preserve_surface
from correction import ArabicContextReranker


def edit_distance_seq(a: List[str], b: List[str]) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(reference: str, hypothesis: str) -> float:
    ref = list(preserve_surface(reference))
    hyp = list(preserve_surface(hypothesis))
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance_seq(ref, hyp) / len(ref)


def compute_wer(reference: str, hypothesis: str) -> float:
    ref = preserve_surface(reference).split()
    hyp = preserve_surface(hypothesis).split()
    if not ref:
        return 0.0 if not hyp else 1.0
    return edit_distance_seq(ref, hyp) / len(ref)


def _percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, int(round((p / 100.0) * (len(s) - 1))))
    return s[idx]


def evaluate_predictions(records: List[Dict[str, object]]) -> Dict[str, object]:
    """
    Aggregate metrics from per-sample evaluation dicts with keys:
      clean_text, noisy_text, pred_text, top3_texts, abstained, latency_ms
    """
    n = len(records)
    if n == 0:
        return {"count": 0, "error": "no_records"}

    total_cer = 0.0
    total_wer = 0.0
    top1_hits = 0
    top3_hits = 0
    abstained_count = 0
    latencies: List[float] = []

    # Correction Precision / Recall & False Correction Rate
    tp_corrected = 0   # noisy != clean AND pred == clean
    fp_corrected = 0   # noisy == clean AND pred != clean  (OR wrong rewrite on noisy)
    wrong_rewrite = 0  # pred != noisy AND pred != clean
    valid_inputs = 0   # noisy == clean
    false_corr_on_valid = 0  # noisy == clean AND pred != clean
    error_inputs = 0   # noisy != clean

    for r in records:
        clean = preserve_surface(str(r["clean_text"]))
        noisy = preserve_surface(str(r["noisy_text"]))
        pred = preserve_surface(str(r["pred_text"]))
        top3 = [preserve_surface(str(t)) for t in r.get("top3_texts", [])]
        abstained = bool(r.get("abstained", False))
        latencies.append(float(r.get("latency_ms", 0.0)))

        total_cer += compute_cer(clean, pred)
        total_wer += compute_wer(clean, pred)

        if pred == clean:
            top1_hits += 1
        if clean in top3 or pred == clean:
            top3_hits += 1
        if abstained:
            abstained_count += 1

        if noisy == clean:
            valid_inputs += 1
            if pred != clean:
                false_corr_on_valid += 1
                fp_corrected += 1
                wrong_rewrite += 1
        else:
            error_inputs += 1
            if pred == clean:
                tp_corrected += 1
            elif pred != noisy:
                fp_corrected += 1
                wrong_rewrite += 1

    precision = tp_corrected / (tp_corrected + fp_corrected) if (tp_corrected + fp_corrected) > 0 else 0.0
    recall = tp_corrected / error_inputs if error_inputs > 0 else 0.0
    fcr = false_corr_on_valid / valid_inputs if valid_inputs > 0 else 0.0

    return {
        "count": n,
        "valid_inputs": valid_inputs,
        "error_inputs": error_inputs,
        "cer": round(total_cer / n, 4),
        "wer": round(total_wer / n, 4),
        "top1_accuracy": round(top1_hits / n, 4),
        "top3_accuracy": round(top3_hits / n, 4),
        "correction_precision": round(precision, 4),
        "correction_recall": round(recall, 4),
        "false_correction_rate": round(fcr, 4),
        "wrong_rewrites": wrong_rewrite,
        "abstention_rate": round(abstained_count / n, 4),
        "latency_mean_ms": round(sum(latencies) / n, 3),
        "latency_p95_ms": round(_percentile(latencies, 95.0), 3),
    }


def run_ablation(
    samples: List[Dict[str, object]],
    vocab_path: Path,
    dataset_kind: str = "synthetic",
) -> Dict[str, object]:
    """
    Compare Raw vs Phase 2 (Candidate Gen) vs Phase 3 (Context Reranker + Abstention).
    Each sample requires: clean_text, noisy_text, and optional context_text.
    """
    gen = ArabicCandidateGenerator.from_json(vocab_path)
    reranker = ArabicContextReranker(gen)

    raw_recs: List[Dict[str, object]] = []
    p2_recs: List[Dict[str, object]] = []
    p3_recs: List[Dict[str, object]] = []

    for s in samples:
        clean = str(s["clean_text"])
        noisy = str(s["noisy_text"])
        ctx = str(s.get("context_text", ""))

        # 1) Raw (no correction)
        raw_recs.append({
            "clean_text": clean,
            "noisy_text": noisy,
            "pred_text": noisy,
            "top3_texts": [noisy],
            "abstained": False,
            "latency_ms": 0.0,
        })

        # 2) Phase 2 only (pick Top-1 candidate unless abstained)
        t0 = time.perf_counter()
        out2 = gen.generate(noisy, k=3)
        dt2 = (time.perf_counter() - t0) * 1000.0
        cands2 = out2["candidates"]
        pred2 = noisy if out2["abstained"] or not cands2 else str(cands2[0]["text"])
        p2_recs.append({
            "clean_text": clean,
            "noisy_text": noisy,
            "pred_text": pred2,
            "top3_texts": [str(c["text"]) for c in cands2],
            "abstained": bool(out2["abstained"]),
            "latency_ms": dt2,
        })

        # 3) Phase 3 (Context Reranker + valid-word protection + Abstention)
        t1 = time.perf_counter()
        out3 = reranker.rerank(noisy, context_text=ctx, k=3)
        dt3 = (time.perf_counter() - t1) * 1000.0
        cands3 = out3["candidates"]
        p3_recs.append({
            "clean_text": clean,
            "noisy_text": noisy,
            "pred_text": str(out3["corrected_text"]),
            "top3_texts": [str(c["text"]) for c in cands3],
            "abstained": bool(out3["abstained"]),
            "latency_ms": dt3,
        })

    return {
        "dataset_kind": dataset_kind,
        "warning": (
            "Synthetic benchmark only — does NOT represent real user Air-Writing or touchscreen accuracy."
            if dataset_kind == "synthetic"
            else "Real evaluation samples."
        ),
        "raw_input": evaluate_predictions(raw_recs),
        "phase2_candidate_gen": evaluate_predictions(p2_recs),
        "phase3_context_reranker": evaluate_predictions(p3_recs),
    }


def load_jsonl(path: Path) -> List[Dict[str, object]]:
    items: List[Dict[str, object]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            items.append(json.loads(line))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Wasel AI Phase 5 Evaluation Suite")
    parser.add_argument("--dataset", type=Path, required=True, help="Path to evaluation JSONL file.")
    parser.add_argument("--vocab", type=Path, default=APP_DIR / "vocab_registry.json", help="Path to vocab_registry.json")
    parser.add_argument("--kind", choices=("synthetic", "real"), default="synthetic", help="Strictly separate synthetic vs real.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to save JSON report.")
    parser.add_argument("--overwrite", action="store_true", help="Allow overwriting existing report file.")
    args = parser.parse_args()

    samples = load_jsonl(args.dataset)
    report = run_ablation(samples, vocab_path=args.vocab, dataset_kind=args.kind)
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)

    if args.out is not None:
        if args.out.exists() and not args.overwrite:
            raise FileExistsError(f"Refusing to overwrite existing report: {args.out}")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
