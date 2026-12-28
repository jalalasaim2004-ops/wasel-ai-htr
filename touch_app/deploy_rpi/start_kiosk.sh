#!/usr/bin/env bash
# Start Wasel AI Arabic Touchscreen server offline and launch Chromium in Kiosk Mode (Raspberry Pi OS).
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${WASEL_PORT:-8765}"
export WASEL_OCR_BACKEND="${WASEL_OCR_BACKEND:-auto}"

python3 "${APP_DIR}/server.py" "${PORT}" &
SERVER_PID=$!
trap "kill ${SERVER_PID} 2>/dev/null || true" EXIT

# Wait until local server responds
for _ in $(seq 1 30); do
  if python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:${PORT}/health', timeout=1)" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

# Launch Chromium fullscreen kiosk without browser chrome or error popups
chromium-browser \
  --kiosk \
  --noerrdialogs \
  --disable-infobars \
  --disable-session-crashed-bubble \
  --check-for-update-interval=31536000 \
  "http://127.0.0.1:${PORT}"
