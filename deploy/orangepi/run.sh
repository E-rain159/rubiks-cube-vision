#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${RUBIKS_PROJECT_DIR:-$HOME/Projects/RubiksCubeVision}"
CAMERA="${RUBIKS_CAMERA:-/dev/v4l/by-id/usb-HD_Camera_Manufacturer_USB_2.0_Camera-video-index0}"
LOG_DIR="${RUBIKS_LOG_DIR:-$HOME/.local/state/rubiks-cube-vision}"
RECORDING_DIR="${RUBIKS_RECORDING_DIR:-$HOME/Videos/RubiksCubeVision/recordings}"
RESULT_DIR="${RUBIKS_RESULT_DIR:-$HOME/Videos/RubiksCubeVision/results}"

mkdir -p "$LOG_DIR" "$RECORDING_DIR" "$RESULT_DIR"

if [[ -e "$CAMERA" ]]; then
  v4l2-ctl -d "$CAMERA" \
    --set-ctrl=white_balance_temperature_auto=1 \
    --set-ctrl=exposure_auto=3 \
    --set-ctrl=exposure_auto_priority=0 \
    --set-ctrl=power_line_frequency=1 \
    >/dev/null 2>&1 || true
fi

export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}"
export QT_X11_NO_MITSHM=1
export OPENCV_OPENCL_RUNTIME=disabled

cd "$PROJECT_DIR"
exec "$PROJECT_DIR/.venv/bin/python" main.py \
  --source "$CAMERA" \
  --profile fast \
  --camera-width 1280 \
  --camera-height 720 \
  --camera-fps 30 \
  --camera-fourcc MJPG \
  --output-dir "$RECORDING_DIR" \
  --result-dir "$RESULT_DIR" \
  "$@" >>"$LOG_DIR/app.log" 2>&1
