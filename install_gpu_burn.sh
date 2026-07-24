#!/usr/bin/env bash
set -euo pipefail

script_dir="$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
python="${GPU_BURN_PYTHON:-python3}"

if ! command -v "$python" >/dev/null 2>&1; then
  printf 'Python interpreter not found: %s\n' "$python" >&2
  exit 1
fi

if ! "$python" -c 'import paddle; assert paddle.is_compiled_with_cuda()' >/dev/null 2>&1; then
  printf '%s\n' 'A CUDA-enabled PaddlePaddle installation is required.' >&2
  printf '%s\n' 'Install the appropriate paddlepaddle-gpu build before gpu-burn.' >&2
  exit 1
fi

exec "$python" -m pip install --no-deps "$@" "$script_dir"
