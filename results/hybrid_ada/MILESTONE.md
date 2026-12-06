# Hybrid ADA screening milestone

**No-go. Shelve the current mechanism for encoder pretraining.** With one full-attention layer, the two ADA hybrids achieved 63–65% on unseen key–value assignments. Replacing either matched SWA window with ADA nevertheless lowered recall and increased measured optimizer-step time. The narrower ADA hybrid also lost to the wider SWA control. Neither matched comparison met the prespecified expansion gate. The study stops after seed 17, with no six-layer or language-model run. The earlier standalone failure diagnosis still stands. [Screening protocol](PROTOCOL.md) · [Standalone diagnosis](../diagnostics/MILESTONE.md)

## Matched quality and convergence

A = full/Min-512/Min-512, B = full/Mid-512/Mid-512, C = full/Mid-256/Mid-256, D = full/Min-256/Min-256 and E = full/full/full. Global attention comes first in every hybrid. All arms start from identical shared weights and receive the same 38,400 episodes, batch size 32, fused AdamW and 1,200 updates. Recall uses three layers, width 64, two heads and FFN 128. A, D and E have 132,832 trainable parameters. B and C have 132,964. The paired comparisons use common labels and the same 1,024 evaluation episodes per split.

**Window semantics matter here.** The archived task has 128 tokens. On its original coordinates, both literal windows cover the entire sequence. All A–E schedules therefore reduce to the same exact operator and E supplies their common reference. To activate compression while preserving every original episode, we placed token j at position 8j of a 1,024-position sequence, with the intervening positions invalid. This maps the literal 512/256 windows and 64-position pooling blocks exactly to compact windows 64/32 and blocks of 8. Recall training uses this compact equivalent, keeps the original no-RoPE setting and makes no change to the key–value partitions, assignments, distractors, query placement or labels. Fresh episodes use the archived training distribution and independent RNG 62017. Generalization uses the archived pair-disjoint test episodes. The timing experiment below uses *fully occupied* 1,024- and 2,048-token sequences. The compact recall task does not measure natural-text quality or retrieval with 1,024 distinct valid tokens.

### Terminal checkpoints at 1,200 steps

| Arm | Fresh % | Validation % | Pair-disjoint % | Swapped % | Active train s | Peak MiB |
|---|---|---|---|---|---|---|
| A | 100.00 | 67.19 | 65.92 | 67.48 | 2.297 | 140.8 |
| B | 100.00 | 66.02 | 64.94 | 66.11 | 3.758 | 180.3 |
| C | 99.61 | 64.45 | 63.48 | 66.60 | 3.554 | 168.6 |
| D | 100.00 | 67.97 | 68.07 | 70.61 | 2.355 | 94.3 |
| E | 99.71 | 77.54 | 78.22 | 79.20 | 2.470 | 139.1 |

The following are paired **percentage-point** differences. Intervals are percentile intervals from 5,000 resamples of whole matched test items with RNG 1701, conditional on the single training seed. They do not quantify training-seed variability.

| Comparison | Final test delta [95% interval] | Equal-time test delta [95% interval] | Final validation delta | Equal-time validation delta | 2,048 step-time ratio |
|---|---|---|---|---|---|
| B-A | -0.98 [-3.32, +1.37] | -6.35 [-8.59, -4.10] | -1.17 | -7.81 | 1.75× |
| C-D | -4.59 [-7.42, -1.56] | -7.42 [-9.86, -4.98] | -3.52 | -6.74 | 1.80× |
| C-A | -2.44 [-4.88, +0.10] | -3.22 [-5.47, -0.98] | -2.73 | -6.45 | 1.73× |

B versus A has a terminal interval spanning zero. C versus D was worse on held-out pairs even before accounting for cost. Fresh accuracy was nearly saturated in every arm. Neither the item-level intervals nor the near-perfect fresh accuracies establish differences in language-model quality. [Paired data and timings](summary_17.json)

### Common training time and first observed validation thresholds

The common budget was the shortest measured terminal training time, 2.297 s. Each arm uses its last completed 100-update snapshot at or below that limit. Time includes training input generation, transfer, forward, backward and optimizer, and excludes the first compiled update, validation and snapshot I/O. The table shows actual snapshot times so the discretization is visible. Thresholds are measured only at validation checkpoints, so crossings between checkpoints are unresolved.

| Arm | Matched step | Time s | Fresh % | Validation % | Test % | 50% step / s | 75% step / s | 90% step / s |
|---|---|---|---|---|---|---|---|---|
| A | 1200 | 2.297 | 100.00 | 67.19 | 65.92 | 500 / 0.956 | unreached | unreached |
| B | 700 | 2.196 | 99.80 | 59.38 | 59.57 | 500 / 1.578 | unreached | unreached |
| C | 700 | 2.187 | 99.90 | 60.74 | 62.70 | 500 / 1.564 | unreached | unreached |
| D | 1100 | 2.160 | 100.00 | 67.48 | 70.12 | 500 / 0.988 | unreached | unreached |
| E | 1100 | 2.267 | 99.71 | 77.54 | 75.88 | 500 / 1.031 | 700 / 1.438 | unreached |

All five passed 50% validation at the 500-step observation; both Mid models took longer to get there than their same-window SWA controls. E alone reached 75%. The plot averages four logged training minibatches per loss point. Raw losses are recorded every 25 updates, validation every 100, including step zero. [Training and validation curves](curves_17.png) · [Example raw trace, strata and predictions](recall_B_17.json)

### Accuracy by direction, distance and distractors

Each cell is terminal pair-disjoint accuracy (%) on 128 items. Direction locates memory relative to query. Physical distances on the 1,024-position layout are eight times the archived distance in native tokens.

| Side | Native distance | Physical range | Distractors | A | B | C | D | E |
|---|---|---|---|---|---|---|---|---|
| right | 40–63 | 320–504 | 3 | 64.84 | 66.41 | 62.50 | 67.19 | 81.25 |
| right | 40–63 | 320–504 | 7 | 67.97 | 67.97 | 65.62 | 75.78 | 78.12 |
| right | 64–95 | 512–760 | 3 | 67.19 | 66.41 | 65.62 | 66.41 | 78.91 |
| right | 64–95 | 512–760 | 7 | 60.94 | 58.59 | 61.72 | 64.84 | 70.31 |
| left | 40–63 | 320–504 | 3 | 69.53 | 67.19 | 62.50 | 67.97 | 80.47 |
| left | 40–63 | 320–504 | 7 | 65.62 | 64.84 | 64.06 | 69.53 | 78.12 |
| left | 64–95 | 512–760 | 3 | 63.28 | 64.84 | 60.94 | 60.16 | 78.91 |
| left | 64–95 | 512–760 | 7 | 67.97 | 63.28 | 64.84 | 72.66 | 79.69 |

### Literal BF16 evaluation

We replayed the terminal checkpoints directly on the sparsely occupied 1,024-position layout on the GPU. These rows report measured BF16 accuracies and itemwise agreement with the compact execution used during training. CPU FP64 tests also check equality of outputs, inputs' gradients and all active parameter gradients for all five window/mode combinations.

| Arm | Fresh % | Fresh agreement % | Pair-disjoint % | Pair-disjoint agreement % |
|---|---|---|---|---|
| A | 100.00 | 100.00 | 65.92 | 99.71 |
| B | 100.00 | 100.00 | 64.94 | 99.90 |
| C | 99.61 | 100.00 | 63.48 | 99.80 |
| D | 100.00 | 100.00 | 68.07 | 99.80 |
| E | 99.71 | 100.00 | 78.22 | 100.00 |

## RTX 5070 Ti stack benchmark

Matched three-layer stacks, width 384, six heads, FFN 1024, B=1, BF16 autocast, FP32 parameters, RoPE, fused AdamW and one binary readout. Each shape/arm used a fresh process and empty Inductor and Triton caches. Layout preparation and cold first training step are timed separately. Each row is the median of three rounds of ten iterations after three warmup updates. Forward includes the scalar loss with gradients enabled; backward is measured separately with CUDA events. Step is synchronized wall time for zero-grad, forward, backward and optimizer; tokens/s uses that same time. Peak is allocated training memory. Score count is visible entries **per head** summed over all three layers. It accounts for clipped windows and partial far blocks. The raw JSON also records compiler frame time and every timing round.

| Tokens | Arm | Forward ms | Backward ms | Step ms | Tokens/s | Peak MiB | Layout s | Cold step s | Scores/head |
|---|---|---|---|---|---|---|---|---|---|
| 1024 | A | 0.68 | 0.87 | 1.79 | 572,014 | 189.9 | 3.56 | 7.21 | 1,966,080 |
| 1024 | B | 1.28 | 1.45 | 2.76 | 370,605 | 240.6 | 4.67 | 20.57 | 2,005,968 |
| 1024 | C | 1.05 | 1.37 | 2.51 | 407,997 | 240.6 | 4.64 | 20.49 | 1,593,800 |
| 1024 | D | 0.66 | 0.90 | 1.71 | 598,775 | 189.9 | 3.98 | 7.17 | 1,540,096 |
| 1024 | E | 0.71 | 0.96 | 1.81 | 564,201 | 188.9 | 0.24 | 5.65 | 3,145,728 |
| 2048 | A | 0.63 | 1.30 | 2.20 | 931,369 | 239.3 | 4.66 | 7.15 | 6,160,384 |
| 2048 | B | 1.22 | 2.36 | 3.85 | 531,867 | 336.7 | 5.65 | 21.08 | 6,368,144 |
| 2048 | C | 1.19 | 2.29 | 3.81 | 537,791 | 336.7 | 5.64 | 20.90 | 5,448,072 |
| 2048 | D | 0.61 | 1.24 | 2.11 | 970,441 | 239.3 | 4.67 | 7.16 | 5,210,112 |
| 2048 | E | 0.75 | 1.63 | 2.63 | 779,975 | 242.5 | 0.25 | 5.72 | 12,582,912 |

At 2,048 tokens C used about 12% fewer visible scores than A but took 73% longer per update. The extra pooling, wider factorized Q/K, boundary-fragment processing and fusion are included in these timings; the experiment did not isolate their individual costs. All ten cases completed on the 16 GB card. No eager or alternative-backend fallback was requested or observed. Full, unpadded MHA uses Flash SDPA; masked SWA and Mid use Triton FlexAttention. Results cover only this batch size, backbone and GPU. [Example raw timing rounds](bench_C_2048.json) · [Measured environment](environment.json)

## Operator and correctness

Each layer takes an immutable mode, total window, compression block size, representative count and RoPE flag. Min dispatches to exact SWA and Max to exact bidirectional MHA; neither has a compressor module. A window covering the complete context takes the full path. Mid supports one mean1 representative or two complementary soft2 representatives. All screening runs use two. Calibration and adaptive thresholds stay off. Packing follows the existing block-aligned document-boundary contract.

The SWA window contains offsets −floor(W/2) through W−floor(W/2)−1. Mid exposes exactly these raw positions, with two mass-corrected soft2 slots per nonempty far block or far fragment in the measured configuration. A block straddling a window edge contributes only its distant members, retaining their original soft2 assignments and the original block's RoPE anchor. Prefix and suffix sums avoid computing new memberships per query. FlexAttention handles raw local tokens and fully distant blocks with the original head scaling; a differentiable log-sum-exp combines its result with up to two boundary fragments. Every valid source appears once. The compiled path uses ordinary PyTorch and existing kernels.

The CPU suite passed 58 tests. It covers exact endpoint agreement including gradients, endpoint compressor bypass, bidirectionality, document isolation, agreement with prior factorized ADA on aligned windows, arbitrary off-grid boundaries against an independent per-query oracle, mass accounting, and the sparse/compact coordinate mapping.

| BF16 compiled mode | Output relative L2 | Worst input or parameter gradient relative L2 |
|---|---|---|
| min | 0.003832 | 0.004809 |
| mid | 0.003989 | 0.009476 |
| max | 0.003783 | 0.004959 |

All three modes completed a static fullgraph forward/backward and a finite AdamW update on packed CUDA inputs. The full CUDA regression suite passed 18 tests with one inherited expected failure for the separate native-BF16 adaptive-threshold gradient case. It is disabled in this study. [CPU test output](tests_cpu.txt) · [CUDA regression output](tests_cuda_regression.txt) · [Numerical parity measurements](cuda_parity.json)

## Reproduction and scope

The source snapshot for the measured operator and training/benchmark drivers is commit `c16d32c`. The final repository also includes the analysis and literal replay drivers. Source and checkpoint manifests identify the measured artifacts. Each terminal checkpoint contains model, optimizer, configuration and training RNG state. Equal-time intermediate files contain model weights. Use a fresh directory for a new reproduction. The 100-step snapshots are temporary inputs to the matched-time analysis. The recorded gates stop the supplied study at seed 17. [Source hashes](sources.json) · [Checkpoint hashes](checkpoints.json) · [Related work](RELATED_WORK.md)

```bash
export PYTHONPATH=src TORCHINDUCTOR_COMPILE_THREADS=3
export TORCHINDUCTOR_CACHE_DIR=/tmp/ada-hybrid-cache TRITON_CACHE_DIR=/tmp/ada-hybrid-triton
out=/tmp/ada-hybrid-reproduction
scratch=/tmp/ada-hybrid-reproduction-snapshots
scripts/bench_hybrid.sh .venv/bin/python "$out"
.venv/bin/python benchmarks/hybrid_recall.py fit --seed 17 --output "$out" --scratch "$scratch"
.venv/bin/python benchmarks/hybrid_recall.py matched --seed 17 --output "$out" --scratch "$scratch"
.venv/bin/python benchmarks/hybrid_literal.py --seed 17 --output "$out"
.venv/bin/python benchmarks/hybrid_summary.py --seed 17 --output "$out" --plot
.venv/bin/python -m pytest -q -m 'not cuda'
.venv/bin/python -m pytest -q -s -m cuda -rx --parity-json="$out/cuda_parity.json"
```

The adjustable-span, pooled-attention and alternating-layer precedents limit any novelty claim for the interface. Single-seed synthetic retrieval cannot establish general superiority of SWA or ADA. It does establish that these two Mid configurations failed the agreed screen on the target GPU. Retain the implementations and negative results as controls; there is no empirical case here for a language-model pilot.
