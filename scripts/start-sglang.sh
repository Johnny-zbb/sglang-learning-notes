#!/usr/bin/env bash
set -euo pipefail
source "$HOME/sglang-env/bin/activate"
export SGLANG_USE_MODELSCOPE=true
export CC=gcc
CUDA_LIB="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cu13/lib"
if [[ ! -f "$CUDA_LIB/libcudart.so.13" ]]; then
  echo "CUDA runtime not found: $CUDA_LIB/libcudart.so.13" >&2
  exit 1
fi
if [[ ! -e "$CUDA_LIB/libcudart.so" && ! -L "$CUDA_LIB/libcudart.so" ]]; then
  ln -s libcudart.so.13 "$CUDA_LIB/libcudart.so"
fi
export LIBRARY_PATH="$CUDA_LIB${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec sglang serve \
  --model-path Qwen/Qwen3-0.6B \
  --host 127.0.0.1 \
  --port 30000 \
  --mem-fraction-static 0.6 \
  --context-length 8192 \
  --attention-backend triton \
  --sampling-backend pytorch
