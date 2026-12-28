# Wasel AI — Arabic Touchscreen MVP (`touch_app`)

واجهة لمسية عربية خفيفة تعمل **Offline** على **Raspberry Pi 4/5 (Kiosk Mode)** أو محليًا على **Windows** لاختبار الكتابة اليدوية وجمع عينات حقيقية من الشاشة، دون لمس مجلدات المشروع الأخرى (`air-writing-glove` أو `Wasel-AI-Wokwi-Web-Ready`).

## التشغيل السريع

```powershell
python "touch_app\server.py"
```

ثم افتح المتصفح على: `http://127.0.0.1:8080`

## المزايا المتوفرة حاليًا

- لوحة رسم لمسية سلسة (`HTML5 Canvas`) مع دليل خط الكتابة.
- وضعان للكتابة: **كلمة متصلة** و**حرف بحرف**.
- شريط اقتراحات **Top-3** مع آلية **Abstention** عند انخفاض الثقة.
- الحفاظ الكامل على النص العربي الأصلي وفصله عن مفتاح البحث الموحّد (`make_lookup_key`).
- خيار **حفظ عينة** لتجميع صور PNG حقيقية في `touch_app/captures/` لمقارنة محركات OCR العربية (`EasyOCR` / `TrOCR-ONNX`).
- زر **نطق** (نقطة ربط جاهزة لـ `Piper TTS` أو `espeak-ng` على Raspberry Pi مع بديل مؤقت عبر المتصفح).
- إمكانية توسعة القاموس بوضع ملف `vocab_registry.json` مطابق لمخطط **Wasel AI** داخل `touch_app/` دون أي إعادة تدريب.

## نقاط الربط للمراحل القادمة

- **`/recognize`**: ربط `EasyOCR (Arabic)` أو `TrOCR-ONNX INT8`.
- **`/suggest`**: استبدال `levenshtein_distance` بمحرك **Wasel AI Phase 2/3** (`Trie` + `Confusion-Weighted Edit Distance` + `Arabic LM Reranker`).
- **`/speak`**: ربط `Piper TTS` بصوت عربي Offline.

## تشغيل الاختبارات

```powershell
python -X utf8 "touch_app\tests\test_touch_app.py"
```
