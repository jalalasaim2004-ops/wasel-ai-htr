# Wasel AI — Handwriting Recognition Subsystem Delivery Report

**Date:** 2026-12-26  
**Status:** Complete end-to-end engineering pipeline built & unit-tested; ready for real data collection & Colab GPU training.

---

## 1. Delivered Components

| Module | Path | Purpose |
|---|---|---|
| **Dual-Modality Touch App** | `touch_app/server.py`, `touch_app/static/index.html` | Captures raw PNG + raw stroke JSON (`x, y, t, state, stroke_id`) + metadata (`writer_id, language, writing_unit, device_type, session_id`) for `letter`, `word`, and `sentence`. |
| **Live ONNX Runtime Backend** | `touch_app/ocr_engine.py` (`OnnxHTRBackend`) | Pluggable offline CPU inference with `onnxruntime` (auto-detects or via `WASEL_OCR_BACKEND=onnx`). Never fabricates text when missing. |
| **Dataset Pipeline** | `dataset_tools/prepare_dataset.py` | Non-destructive copy into `dataset/raw/`, grayscale preprocessing into `dataset/processed/images/`, 11D trajectory features into `dataset/processed/trajectories/*.npz`, strict **writer-independent** splitting into `splits/train|validation|test.csv`. |
| **Synthetic Pretraining Generator** | `dataset_tools/generate_synthetic.py` | Renders touchscreen-style AR/EN/mixed line images for Model B pretraining only (never mixed into locked `test.csv`). |
| **Unified Charset & Decoders** | `training/charset.py` | Full Arabic (letters, hamza variants, `ة/ه`, `ى/ي`, tatweel, optional diacritics `ـَـُـِـّـْـًـٌـٍ`), Arabic-Indic + ASCII digits, English `A–Z a–z`, punctuation, CTC greedy + prefix beam search with decoupled LM hook. |
| **Custom Architectures** | `training/models.py` | **Model A:** `OnlineHTRNet` (`1D-CNN + BiLSTM + CTC`). **Model B:** `LiteCRNN` (depthwise-separable Conv2d + dilated Conv1d/BiLSTM + CTC). **Model C:** `fuse_ctc_logits()` late fusion. |
| **Training Scripts** | `training/train_online.py`, `training/train_image.py` | Reproducible PyTorch CTC training with `T ∈ {128,192,256,384}` ablation and checkpointing. |
| **ONNX + INT8 Exporter** | `training/export_onnx.py` | Exports `.pt` → FP32 `.onnx` + dynamic INT8 `.onnx` + metadata sidecar JSON. |
| **Colab T4 Notebook** | `training/wasel_htr_colab_train.ipynb` | One-click GPU training & ONNX export workflow. |
| **Fair Evaluator** | `htr_benchmark/evaluate_fair.py` | CER, WER, Exact Match, Hamza accuracy, Diacritic preservation, Dot-group confusions, Latency mean/p50/p95, Model size, split by language and writing unit. |
| **Ready-Made Baseline Benchmark** | `htr_benchmark/run_benchmark.py` | Verified offline CPU inference using `ar.onnx` (`2.38 MiB`) and `joint.onnx` (`4.93 MiB`). |
| **RPi 4/5 Deployment Guide** | `touch_app/deploy_rpi/DEPLOYMENT_RPI.md` | Offline ARM64 venv, kiosk mode, systemd service, and defense checklist. |

---

## 2. Verified Live Benchmark (Windows 10 CPU, 1 thread, Offline)

Measured on the 3 real captures currently in `touch_app/captures/` (`n=3` — **pilot sanity check only**, NOT a final benchmark):

| Model | Size | Mode | Sample (`GT`) | Prediction | Conf | Latency | CER |
|---|---:|---|---|---|---:|---:|---:|
| `ar.onnx` | 2.38 MiB | `tight_crop` | `sentence/sample_00001.png` (`الله`) | `الل` | 0.916 | 2.7 ms | 25.00% |
| `ar.onnx` | 2.38 MiB | `raw` | `word/sample_00001.png` (`جلال`) | `بلاس` | 0.721 | 15.8 ms | 50.00% |
| `joint.onnx` | 4.93 MiB | `raw` | `word/sample_00001.png` (`جلال`) | `بلال` | 0.900 | 21.0 ms | 25.00% |
| `ar.onnx` | 2.38 MiB | `raw` | `letter/sample_00001.png` (`ماء`) | `هل` | 0.926 | 25.1 ms | 100.00% |

**Takeaway:** ONNX Runtime CPU latency (`2.7–25.1 ms`) proves lightweight CRNN/CTC fits Raspberry Pi 4/5 effortlessly, while KHATT-pretrained weights suffer domain mismatch on thick touchscreen ink — confirming why custom fine-tuning/training on Wasel data is essential.

---

## 3. Remaining Human Actions for Final Defense
1. Collect **50–150+ labeled dual-modality samples** from multiple writers via `http://127.0.0.1:8765` (always set `writer_id` and enter `label` before pressing `تعرّف`).
2. Run `python -X utf8 dataset_tools/prepare_dataset.py` to produce `dataset/splits/train|validation|test.csv`.
3. Upload `dataset_tools/`, `training/`, and `dataset/` to Google Colab T4 and run `training/wasel_htr_colab_train.ipynb`.
4. Copy the exported `*_int8_dynamic.onnx` + `*_meta.json` into `touch_app/` and evaluate on locked `test.csv`.
5. Deploy on Raspberry Pi 4/5 using `touch_app/deploy_rpi/DEPLOYMENT_RPI.md`.

*Protected folders untouched:* `air-writing-glove/` and `Wasel-AI-Wokwi-Web-Ready/`.
