# Wasel AI — دليل النشر والتسليم على Raspberry Pi 4/5 (Offline)

## 1. المتطلبات على Raspberry Pi OS (64-bit ARM)
- `python3` (`3.11+`), `chromium-browser`
- حزم Python الخفيفة فقط (بدون PyTorch):
  ```bash
  python3 -m venv ~/wasel_env
  ~/wasel_env/bin/pip install numpy pillow onnxruntime
  ```

## 2. نسخ ملفات المشروع والنموذج
انسخ مجلد `touch_app/` مع ملف النموذج النهائي `*.onnx` + ملفه المرافق `*.json` (مثل `image_int8_dynamic.onnx` بعد التدريب، أو `ar.onnx` للاختبار الأولي).

## 3. التشغيل بوضع ONNX Offline
```bash
export WASEL_OCR_BACKEND=onnx
export WASEL_ONNX_MODEL=/home/pi/wasel_touch_app/models/image_int8_dynamic.onnx
export WASEL_PORT=8765
bash /home/pi/wasel_touch_app/deploy_rpi/start_kiosk.sh
```

## 4. التشغيل التلقائي عند إقلاع الجهاز (`systemd`)
1. عدّل `WASEL_OCR_BACKEND=onnx` و`WASEL_ONNX_MODEL=...` داخل `wasel-touch.service`.
2. فعّل الخدمة:
   ```bash
   sudo cp deploy_rpi/wasel-touch.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now wasel-touch.service
   ```

## 5. قائمة التحقق قبل التسليم للجنة المناقشة
- [ ] فصل شبكة Wi-Fi / Ethernet والتأكد من التشغيل 100% Offline لمدة 30 دقيقة.
- [ ] اجتياز جميع الاختبارات الآلية (`unittest discover`).
- [ ] التحقق من زمن الاستجابة الفعلي على Raspberry Pi (`≤ 1.0–2.5 s`).
- [ ] عرض جدول المقارنة العادلة على مجموعة الاختبار المقفلة (`test.csv`) مع فصل نتائج العربي عن الإنجليزي.
- [ ] عدم تجاوز معدل التصحيح الخاطئ (`FCR`) نسبة `5–10%` مع إبقاء المخرج البصري الخام ظاهرًا.
