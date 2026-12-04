#!/usr/bin/env bash
set -eu
python_bin=${1:-python}
shift "$(( $# > 0 ? 1 : 0 ))"
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/tmp/ada-inductor-$UID}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/tmp/ada-triton-$UID}
export TORCHINDUCTOR_COMPILE_THREADS=${TORCHINDUCTOR_COMPILE_THREADS:-3}
exec "$python_bin" benchmarks/bench_attention.py "$@"
