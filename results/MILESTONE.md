# ADA v0 milestone on the RTX 5070 Ti

## Gate 0 correctness

The reference suite passed **27/27** CPU tests. The final CUDA suite passed **10/10** GPU tests. Both suites had zero failures and zero skips on their intended device. Marker selection deselected the other suite. PyTorch emitted 14 upstream `torch.jit.script_method` deprecation warnings during the GPU suite. The first stop-on-failure GPU run had one pass and one failure. The tile fix passed all seven original GPU cases. After the forward-only regression was found by benchmarking, its three targeted checks and the final ten-case suite passed.

The host reported an NVIDIA GeForce RTX 5070 Ti (SM 12.0), driver 595.112.07, Python 3.12.16, PyTorch 2.12.0+cu130 and Triton 3.7.0. BF16 CUDA matmul and backward produced finite results. The standalone repository already had an initial commit. Tests used the available CUDA-enabled Python environment. 

The FP64 tests cover two-slot mass and first moments, convex soft centroids, padding and empty blocks, homogeneous-key equivalence, unclamped two-population quadrature, gradients through projections and pooling, and common RoPE translations. At zero content logits, the test with 64 local and 960 far tokens gives 6.25% local probability for alpha zero and 50% for alpha one. The reference and optimized backends support block-aligned document boundaries. A boundary inside a pooling block raises an error.

### BF16 GPU errors against FP32

Relative L2 values below come from two seeds with nonmultiple/partial or empty rows, two heads, D=64, radius zero and trainable captured score terms. The FP32 oracle received the exact same quantized input values. The separate module checks also cover QKV/output and calibration projection gradients.

| Quantity | N=253, tile 128 | N=320, tile 64 |
|---|---:|---:|
| Output | 0.00309 | 0.00303 |
| Q gradient | 0.00397 | 0.00398 |
| K gradient | 0.00412 | 0.00399 |
| V gradient | 0.00360 | 0.00338 |
| Split direction gradient | 0.01209 | 0.01259 |
| Temperature parameter gradient | 0.01944 | 0.00694 |
| Alpha gradient | 0.00337 | 0.00321 |
| Far-bias gradient | 0.00331 | 0.00320 |

All static module cases used `torch.compile(dynamic=False, fullgraph=True)`. One calibrated soft2 module completed a first AdamW update and 20 further updates with no increase in Dynamo’s unique-graph counter. Compiled cases use the Triton FlexAttention backend explicitly, and unrestricted full MHA forces Flash SDPA. Standalone projected-input checks used relative L2 < 5% and peak-scaled absolute error < 6%. Parameter checks used 7% and 8%, respectively. The largest measured relative L2 error among parameter gradients was 3.25% for the soft2 temperature. Per-tensor absolute errors are in [the parity record](cuda_parity.json).

### Compilation issues encountered

1. The first CUDA run passed the 128-token mask tile and failed lowering the 64-token tile. Setting the forward Triton tiles to 64×64 for that mask geometry allowed both forward and backward to compile. Subtracting the common local offset from the full row also reduced numerical cancellation in the calibration gradient.
2. The first B=1, N=1024 forward-only mean1 benchmark hit Inductor’s `convert FlexibleLayout to FixedLayout first` assertion. The uncalibrated path now omits the zero regional offset, and mean1 reads its exact mass directly from the layout’s block count. The original failed row is in [the short-screen log](attention.jsonl). A dedicated regression checks mean1, soft2 and calibrated soft2 inference against FP32 at that shape. No dense fallback or detached learned buffer was used.

## Numerical approximation on shared synthetic Q/K/V

Mean relative L2 output error over five seeds and two heads. Shapes were B=1, N=192, D=16, with 187 valid tokens, L=32 and R=1. The split direction was fixed within each comparison. The rare-outlier fixture deliberately aligns its query and split direction with the exceptional key. The random-positions fixture applies shared RoPE. Other fixtures disable positions to isolate the compressors.

| Case | Block-local | Mean1 | Soft2 | Quadrature2 | Quadrature2, clip 4 |
|---|---:|---:|---:|---:|---:|
| Homogeneous keys per block | 1.068 | <0.00001 | <0.00001 | <0.00001 | <0.00001 |
| Two populations | 0.078 | 0.215 | 0.129 | <0.00001 | <0.00001 |
| Many populations | 0.127 | 0.254 | 0.235 | 0.225 | 0.225 |
| Varying directions | 1.091 | 0.606 | 0.599 | 0.585 | 0.585 |
| One rare outlier | 1.229 | 1.091 | 1.088 | <0.00001 | 0.494 |
| Conflicting values | 2.331 | 0.726 | 0.435 | <0.00001 | <0.00001 |
| Randomized positions | 1.098 | 0.616 | 0.613 | 0.610 | 0.610 |

Soft2 reduced error on the two-population and conflicting-value cases. On the rare-outlier fixture its minimum slot mass fraction was 0.448 and the mean centroid separation was 0.429, despite a key gap of 6. The split left both centroids close to the majority. All the nonempty blocks in this fixture exceeded absolute skewness 4, which explains why clipping the quadrature nodes sacrificed accuracy. Unclamped quadrature remains reference-only. These diagnostics used initial or disabled calibration and synthetic inputs. Encoder quality requires a separate controlled evaluation. The [diagnostic results](approximation.json) include distributions of cosine similarity, output error, far probability and absolute far-probability error, slot mass fraction, separation, centroid norms and skew-clipping frequency.

## Gate 1 engineering decision

**Hold pilot training.** At every tested batch, compiled calibrated ADA exceeded the plan’s 20% stack slowdown threshold at both 1,024 and 2,048 tokens. At 4,096 tokens its forward latency approached the practical hybrid, while its backward pass made optimizer steps 5.04–6.59× as long. Peak allocation remained within 16 GB throughout the stack matrix.

The practical comparison used three pre-norm layers, H=6, D=64, FFN=1024 SwiGLU, BF16 autocast and FP32 AdamW parameters. The hybrid ran centered SWA-512, SWA-512, then Flash SDPA full attention. ADA used three calibrated soft2 layers with L=64, S=2 and R=1. The stacks had 5,325,313 and 5,340,343 parameters, respectively. The input, common projections, readout, objective, seeds, padding and valid-token count matched. Each row below uses two timed rounds with 30 optimizer steps per round and a shared static layout.

| Tokens | Hybrid ms, B=1 | ADA ms, B=1 | ADA/hybrid at B=1 | B=2 | B=4 |
|---:|---:|---:|---:|---:|---:|
| 512 | 1.822 | 2.395 | 1.31× | 1.95× | 2.67× |
| 1,024 | 1.760 | 3.941 | 2.24× | 3.18× | 3.20× |
| 2,048 | 2.138 | 8.415 | 3.94× | 3.73× | 3.98× |
| 4,096 | 4.163 | 27.424 | 6.59× | 5.45× | 5.04× |

![Measured hybrid, one-slot and calibrated ADA step time by batch and length](stack_step.png)

Rebuilding all masks and metadata on every batch preserved the outcome. The calibrated/hybrid ratios with rebuilds were 2.02–2.94× at 1,024 and 3.24–3.88× at 2,048. Across all stack cases, the observed warm standalone layout preparation cost ranged from 0.33 to 1.20 ms. Dynamo reported 3.14–13.99 seconds of frame compilation per stack case across its forward and backward modes. The JSONL also records first-call latency, which includes initialization and execution, and separate first mask creation time. Runs shared persistent Inductor/Triton disk caches.

At B=4 and N=4,096, calibrated ADA used 1,119.3 MiB peak allocated for the step and obtained 205,484 valid tokens/s. The hybrid used 965.4 MiB and obtained 1,043,403 valid tokens/s. Across the tested grid, the highest step throughputs were 416,377 valid tokens/s for calibrated ADA (B=4, N=512) and 1,214,215 for the hybrid (B=4, N=1,024). The grid's largest batch was four; the physical maximum fitting batch remains unmeasured. Throughput here covers a small synthetic stack with a per-token binary head, and excludes embeddings, a generator and data loading. These measurements support an engineering decision about this kernel and hardware. Downstream model quality remains an open question.
