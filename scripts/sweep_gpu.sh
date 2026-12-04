#!/usr/bin/env bash
# Full Gate 1 matrix. Resume the same command after resolving a failure.
set -eu
python_bin=${1:-python}
common=(--lengths 1024 2048 512 4096 --batches 1 2 4 --resume)
scripts/bench_gpu.sh "$python_bin" --scope stack --variants hybrid calibrated mean1 soft2 full swa512 block_local \
    "${common[@]}" --modes forward backward step step_rebuild --output results/stack_sweep.jsonl
scripts/bench_gpu.sh "$python_bin" --scope attention --variants full swa512 swa192 block_local mean1 soft2 calibrated \
    "${common[@]}" --output results/attention_sweep.jsonl
