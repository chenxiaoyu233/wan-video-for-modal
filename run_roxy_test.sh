#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON="./venv/bin/python"
IMAGE="RoxyAnime.jpg"
OUT="roxy_flower_dance_480p_41f_seed42.mp4"
PROMPT="洛琪希在花田里跳舞. 场景和人物见参考图片. 摄像机环绕人物移动"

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

exec "$PYTHON" wani2v.py \
  --image "$IMAGE" \
  --prompt "$PROMPT" \
  --size 832x480 \
  --frames 41 \
  --fps 16 \
  --seed 42 \
  --gpu H100 \
  --out "$OUT"
