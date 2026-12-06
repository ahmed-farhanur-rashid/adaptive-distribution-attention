#!/usr/bin/env bash
set -euo pipefail
python_bin=${1:-.venv/bin/python}
out=${2:-results/hybrid_ada}
mkdir -p "$out"
export PYTHONPATH=src TORCHINDUCTOR_COMPILE_THREADS=3
cache=$(mktemp -d /tmp/ada-hybrid-bench.XXXXXX)
for n in 1024 2048; do
  for arm in A B C D E; do
    echo "Benchmark $arm at $n"
    TORCHINDUCTOR_CACHE_DIR="$cache/$arm-$n/inductor" TRITON_CACHE_DIR="$cache/$arm-$n/triton" \
      "$python_bin" benchmarks/hybrid_ada.py "$arm" "$n" --output "$out/bench_${arm}_${n}.json"
  done
done
