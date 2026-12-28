# Wasel AI — AutoML Leaderboard

- **Timestamp (UTC):** `2026-12-28T22:17:26.829431+00:00`
- **Evaluation Source:** `captures_pilot` (`n=3`)
- **Writer Leakage Free:** `True`
- **Winner:** `baseline_ar_crop`

| Rank | Model | Kind | Size (MB) | CER | WER | Exact Match | Latency p50/p95 (ms) | Gate |
|---:|---|---|---:|---:|---:|---:|---:|---|
| 1 | `baseline_ar_crop` | `baseline_onnx` | 2.38 | 54.55% | 100.00% | 0.00% | 3.0 / 3.4 | PASS |
| 2 | `baseline_ar_raw` | `baseline_onnx` | 2.38 | 63.64% | 100.00% | 0.00% | 18.0 / 19.1 | PASS |
| 3 | `ppocrv5_ar_crop_rtl` | `ppocr_onnx` | 7.63 | 63.64% | 100.00% | 0.00% | 26.0 / 37.6 | FAIL (CER 63.64% >= baseline 54.55%) |
| 4 | `ppocrv5_ar_raw_rtl` | `ppocr_onnx` | 7.63 | 63.64% | 100.00% | 0.00% | 57.9 / 61.8 | FAIL (CER 63.64% >= baseline 54.55%) |
| 5 | `baseline_joint_raw` | `baseline_onnx` | 4.93 | 72.73% | 100.00% | 0.00% | 14.3 / 16.9 | PASS |
| 6 | `ppocrv5_ar_raw_ltr` | `ppocr_onnx` | 7.63 | 72.73% | 100.00% | 0.00% | 32.8 / 58.8 | FAIL (CER 72.73% >= baseline 54.55%) |
| 7 | `baseline_joint_crop` | `baseline_onnx` | 4.93 | 81.82% | 100.00% | 0.00% | 4.2 / 4.7 | PASS |
| 8 | `ppocrv5_ar_crop_ltr` | `ppocr_onnx` | 7.63 | 100.00% | 100.00% | 0.00% | 33.8 / 51.0 | FAIL (CER 100.00% >= baseline 54.55%) |
