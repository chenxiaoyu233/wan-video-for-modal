#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON="./venv/bin/python"
IMAGE="kokkoro.jpg"
OUT="kokkoro_orbit_720p_81f_seed42.mp4"
SIZE="720x1280"
FRAMES="81"
PROMPT="参考图片中的人物、服装、姿态、光线和背景保持一致. 人物做轻微自然的呼吸和眨眼, 发丝和衣摆随动作轻轻摆动. 摄像机缓慢、平稳地环绕人物移动, 保持角色外观和五官稳定, 画面清晰, 细节稳定."

if [[ ! -x "$PYTHON" ]]; then
  echo "error: expected executable Python at $PYTHON" >&2
  exit 1
fi

if [[ ! -f "$IMAGE" ]]; then
  echo "error: missing reference image: $IMAGE" >&2
  exit 1
fi

if ! "$PYTHON" -c "import modal" >/dev/null 2>&1; then
  echo "error: modal is not importable from $PYTHON" >&2
  echo "activate or repair the venv, then try again" >&2
  exit 1
fi

echo "launching Modal high-quality test with $PYTHON"

exec "$PYTHON" -u wani2v.py \
  --image "$IMAGE" \
  --prompt "$PROMPT" \
  --size "$SIZE" \
  --frames "$FRAMES" \
  --fps 16 \
  --seed 42 \
  --gpu H100 \
  --mode lightning \
  --out "$OUT"
