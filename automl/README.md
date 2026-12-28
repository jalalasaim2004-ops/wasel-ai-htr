# Wasel AI — بيئة AutoML للتطوير والاختبار التلقائي

بيئة آلية تدير دورة حياة النماذج بالكامل:
1. تجهيز البيانات وفحص **عدم تسريب الكتّاب** (`writer_id`) بين `train / validation / test`.
2. توليد صور عربية صناعية للتدريب المسبق فقط (لا تدخل في `test.csv`).
3. تدريب عدة معماريات خفيفة تلقائيًا (`LiteCRNN: conv/bilstm` و`OnlineHTRNet: T=128/192/256`).
4. تصدير النماذج إلى **ONNX FP32 + INT8 Dynamic**.
5. اختبار عادل ومقارنة مع النماذج المرجعية (`ar.onnx`، `joint.onnx`) عبر **Quality Gate** (CER، الحجم، زمن p95).
6. إصدار لوحة ترتيب (`automl/reports/leaderboard.md` و`leaderboard.json`) وترقية النموذج الفائز إلى `automl/winner/`.

## التشغيل المحلي السريع (Windows — Offline Benchmark & Gate)
```powershell
powershell -ExecutionPolicy Bypass -File "automl\run_local_test.ps1"
```

## التشغيل الكامل للتدريب والاختبار (Google Colab T4)
ارفع `wasel_colab_pack_ar.zip` وشغّل `automl/wasel_automl_colab.ipynb`، أو نفّذ:
```bash
python -X utf8 automl/auto_pipeline.py --mode full
```
