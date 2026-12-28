# Wasel AI — نقطة حفظ مساحة العمل للاستكمال لاحقًا

**التاريخ:** 2026-12-24  
**الحالة:** جميع المكونات البرمجية في `touch_app/` محفوظة على القرص ومجتازة **27/27 اختبارًا آليًا**.  
**ملاحظة أمان:** لم يتم تعديل `air-writing-glove` أو `Wasel-AI-Wokwi-Web-Ready` أو ملف `c:\Users\Elite\Downloads\ai_studio_code.py` الأصلي.

---

## 1. ما تم حفظه وإنجازه

- **تدقيق وإصلاح Phase 1 (NLP):**
  - النسخة المصححة الكاملة (18/18 اختبارًا محليًا، `25.00%` نظيفة بالضبط، استخدام فعلي لقوالب السياق، منع التكرار، حماية الملفات من الاستبدال):
    `C:\Users\Elite\.gemini\antigravity\brain\c3513213-b935-4a82-acba-c1b91aa66738\scratch\cell2_fixed.py`
- **تطبيق الشاشة اللمسية المستقل (`d:\مشاريع ومواقع\Wasel AI\touch_app\`):**
  - `vocab_registry.json` — قاموس Wasel AI (60 مفردة: 47 فصحى + 13 يمنية).
  - `candidate_generation.py` — Phase 2 (`VocabTrie` + `Confusion-Weighted Edit Distance` + `Bigram` + `Abstention`).
  - `correction.py` — Phase 3 (`ArabicContextReranker` + حماية الكلمات الصحيحة + اتساق اللهجة + `Abstention`).
  - `ocr_engine.py` — معالجة صور الكتابة العربية (`Pillow` + `NumPy`) + محوّلات `EasyOCR` / `TrOCR` / `Tesseract` / `Stub`.
  - `evaluate.py` — Phase 5 (`CER`, `WER`, `Top-1`, `Top-3`, `Precision`, `Recall`, `FCR`, `Abstention`, `Latency mean/P95`).
  - `benchmark_ocr.py` — مقارنة محركات OCR على العينات الحقيقية المحفوظة في `captures/`.
  - `server.py` + `static/index.html` — واجهة عربية RTL لمسية (كلمة متصلة / حرف بحرف / `Top-3` / `نطق` / `حفظ عينة`).
  - `deploy_rpi/start_kiosk.sh` + `deploy_rpi/wasel-touch.service` — ملفات التشغيل التلقائي Offline بوضع Kiosk على Raspberry Pi.
  - `tests/` — 5 ملفات اختبار (`27` اختبارًا، جميعها ناجحة).

---

## 2. أوامر التشغيل عند العودة

```powershell
# تشغيل تطبيق الشاشة اللمسية محليًا
python -X utf8 "touch_app\server.py"
# الرابط: http://127.0.0.1:8765

# تشغيل جميع الاختبارات (27 اختبارًا)
python -X utf8 -m unittest discover -s "touch_app\tests" -p "test_*.py" -v
```

---

## 3. الخطوات المتبقية عند الاستئناف

1. تشغيل نسخة **Cell 2** المصححة في **Google Colab** والتحقق من `MyDrive/wasel_nlp/` لإغلاق Phase 1 رسميًا على Drive.
2. جمع **50–150 عينة كتابة يدوية حقيقية** على الشاشة عبر زر `حفظ عينة: تشغيل` (مع كتابة `label`).
3. تثبيت محرك OCR عربي (مثل `pip install easyocr`) على Raspberry Pi أو Colab وتشغيل:
   `WASEL_OCR_BACKEND=easyocr python touch_app/server.py`
   ثم مقارنة المحركات عبر `python touch_app/benchmark_ocr.py`.
4. ربط **Offline TTS** (`Piper TTS` أو `espeak-ng`) داخل نقطة النهاية `/speak` على Raspberry Pi.
5. مراجعة المفردات اليمنية الـ 13 مع متحدث أصلي وتحديث `verified_by_native: true` عند اعتمادها.
