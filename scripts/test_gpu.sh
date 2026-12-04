#!/usr/bin/env bash
set -eu
# Use the active Python environment, or pass the CUDA-enabled interpreter path.
python_bin=${1:-python}
shift "$(( $# > 0 ? 1 : 0 ))"
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/tmp/ada-inductor-$UID}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/ada-triton-$UID}
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-3}
exec "$python_bin" -m pytest -q -m cuda -x --parity-json=results/cuda_parity.json "$@"
