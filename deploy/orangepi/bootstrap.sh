#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="${1:-$HOME/Projects/RubiksCubeVision}"

sudo apt-get update
sudo apt-get install -y \
  python3-numpy \
  python3-opencv \
  python3-pyqt5 \
  python3-venv \
  libxcb-xinerama0 \
  v4l-utils \
  ffmpeg

python3 -m venv --system-site-packages "$PROJECT_DIR/.venv"
"$PROJECT_DIR/.venv/bin/python" -m pip install --upgrade pip
"$PROJECT_DIR/.venv/bin/python" -m pip install \
  -r "$PROJECT_DIR/requirements-orangepi.txt"

mkdir -p \
  "$HOME/Videos/RubiksCubeVision/recordings" \
  "$HOME/Videos/RubiksCubeVision/results" \
  "$HOME/Videos/RubiksCubeVision/test-data" \
  "$HOME/.local/state/rubiks-cube-vision"

echo "Orange Pi environment ready: $PROJECT_DIR/.venv"
