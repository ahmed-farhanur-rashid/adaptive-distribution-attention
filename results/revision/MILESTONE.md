# ADA revision · factorized scores and adaptive soft2 threshold

**Recommendation.** Keep the factorized implementation for further evaluation and hold pretraining. Its calibrated backward kernel fell from 3.57 to 0.36 ms, while its optimizer steps remained 36% and 21% longer than the hybrid at 1,024 and 2,048 tokens. The learnable threshold improved positive-tail isolation but introduced a directional trade-off and a combined BF16 gradient failure.

## Experiment design

Both options default off. `factorized_scores` changes the implementation of the score, while `adaptive_threshold` changes the representatives. The original additive dense oracle, captured-score FlexAttention path, checkpoint parameter names for existing configurations, and Gate 1 records remain available. The revision uses synthetic projected inputs and synthetic optimizer-step microbenchmarks. Pilot and full pretraining remain on hold.

**Score factorization.** For content dimension D and raw local/far regional offsets ℓ and f, append √D × [1, ℓ, f] to each already-rotated Q. Append [0, 1, 0] to raw K and [log(m), 0, 1] to each summary K. The extended dot product divided by √D yields the original unshifted local or far logit, including the learned mass and calibration. For empty slots use a finite dummy log and exclude them with the existing mask. Zero-padding the extended Q/K to 128 at D=64 leaves the scale at 1/8. V stays 64-dimensional. All learnable terms differentiate through ordinary tensor operations. The factorized Flex call uses its identity score modification. Optional signed distance-table bias uses the original path.

**Adaptive threshold.** Each head has one extra scalar t. After standardization, replace z by z − 4 tanh(t) in the original temperature-scaled sigmoid. With zero initialization this reproduces the original assignments. Both complementary positive weights feed the same K/V weighted averages. One head threshold is shared across all blocks. A positive fitted threshold can specialize a head for the positive tail of this particular projection.

## Numerical validation

The CPU suite passed **34/34**. The CUDA suite had **14 passed, one expected accuracy failure**, and 14 upstream PyTorch deprecation warnings. A test marked as an expected failure still misses its numerical gate. Outputs and parameter gradients were checked against the additive oracle, with mixed padding, block-aligned document isolation and an all-padding row in the module test. That test uses nonzero calibration weights and nonzero thresholds for threshold-enabled variants. All tested experimental module configurations also completed 20 fixed-shape optimizer iterations with no new Dynamo graphs. The FP64 tests compare the unshifted raw logits and their VJPs to 1e−12 at D=4, 13 and 64, and check the threshold derivative by finite differences.

| Module comparison against FP32 | Output relative L2 | Threshold gradient, first VJP | Threshold gradient, eight VJPs |
|---|---:|---:|---:|
| Native BF16 factorized, original soft2 | 0.292% | — | — |
| Native BF16 captured scores, adaptive threshold | 0.286% | 10.70% | 6.19% |
| Native BF16 factorized + adaptive threshold | 0.301% | 30.68% | **12.89%** |
| BF16 projections, explicit FP32 factorized core + threshold | 0.283% | 0.35% | 0.45% |

The threshold is only two scalars in this test. After the initial single-probe discrepancy, the additional diagnostic used eight independent loss directions with the original 7% relative and 8% peak-scaled limits on the concatenated threshold gradient. Both the individual and aggregate errors are retained. The combined native BF16 path also exceeded the peak-scaled limit (10.30%). Encoding integer and fractional log mass separately still missed the gate (9.70% relative), so the released implementation uses the simpler three-coordinate encoding. The explicit `factorized_fp32=True` option promotes the projected inputs through pooling, RoPE and the attention kernel, and returns the original activation dtype.

With FP32 projected inputs, the compiled combined path produced 0.00040% relative output error. The largest of the eight gradient errors was 0.0306% for temperature; the threshold error was 0.00192%. The stock FP32 kernel requested 107,776 bytes of shared memory against a 101,376-byte limit. Using 32×32 Triton tiles for FP32 fixed compilation. A diagnostic initially attempted to reuse an autograd graph whose buffers Inductor had donated; independent forwards for each VJP resolved that test-harness issue. [Final CUDA errors](final_cuda_parity.json) · [Split-log experiment](split_mass_parity.json)

## Held-out approximation

Only the named compressor parameter was fitted, using Adam for 120 updates at learning rate 0.06, six fitting seeds and five disjoint evaluation seeds. Queries, the split direction and the rare-key displacement were deliberately aligned in the controlled rare-key fixtures. Each 32-token block contained 1, 2 or 4 rare keys during fitting. Positions were randomized within each block, and values varied by block. Evaluation also included an unseen count of three. The full-MHA target used exactly the same Q/K/V. All compression comparisons in this table disable calibration. The generic cases reuse the original fixtures.

| Held-out case, mean relative L2 to full MHA | Mean1 | Original soft2 | Temperature-only fit | Threshold-only fit, positive tail | Unclamped quadrature |
|---|---:|---:|---:|---:|---:|
| One positive outlier / 32 | 0.992 | 0.989 | 0.987 | **0.366** | <0.00001 |
| Three positive minority keys / 32 | 1.043 | 1.025 | 0.999 | **0.616** | <0.00001 |
| One negative outlier / 32 | 0.992 | 0.989 | 0.987 | 0.992 | <0.00001 |
| Two populations | 0.215 | 0.129 | **0.023** | 0.212 | <0.00001 |
| Conflicting values | 0.726 | 0.435 | **0.093** | 0.715 | <0.00001 |
| Randomized positions with RoPE | 0.616 | 0.613 | 0.611 | 0.615 | 0.610 |

For a single positive outlier, the best slot's minority weight fraction rose from **6.93% to 87.09%**. It retained **96.15%** of the outlier's weight. At three positive minority tokens, purity reached 91.43%, while minority weight captured by that slot fell to 38.54%. The two positive-tail fitted thresholds were 3.39 and 3.45 standardized units. Mirroring the keys reduced the fitted slot’s purity to 3.15%. A separate fit on equally weighted positive and negative examples settled on negative thresholds for both heads and reversed the specialization. The result supports directional minority isolation. Its transfer to mixed populations was weak, including a loss relative to original soft2 on the two-population and conflicting-value fixtures. These are controlled measurements with frozen directions; learned language-model behavior is unmeasured. [All cases and distributions](threshold.json)

## Training throughput on the RTX 5070 Ti

All 18 cases completed without OOM or backend fallback. B=2, H=6, D=64, three pre-norm layers, width 384, SwiGLU width 1,024, fused AdamW, synthetic binary token head, and no padding. Hybrid is SWA-512 / SWA-512 / full Flash SDPA. Matched ADA layers use L=64, R=1, S=2. Configurations share the random inputs, common parameter initialization and objective. BF16 autocast uses FP32 model parameters; the final row explicitly uses FP32 for the attention core. All threshold benchmark rows begin with zero thresholds and use disabled regional calibration. The threshold purity probe fits on separate synthetic data.

Event times are the mean of two within-round median step times. Each round has 30 timed iterations after ten warmups. Valid-token throughput uses synchronized wall time. The JSONL also gives forward, forward+backward, step including mask rebuild, p90, allocated/reserved bytes, compiler and first-call times. [All timing and memory records](stack.jsonl)

| Three-layer stack | 1,024 step ms | Valid tok/s | 2,048 step ms | Valid tok/s |
|---|---:|---:|---:|---:|
| Full MHA | 2.213 | 939,174 | 4.181 | 961,567 |
| MHA+SWA hybrid | **2.014** | **1,004,003** | **3.632** | **1,116,290** |
| Mean1, mass correction | 2.171 | 911,840 | 3.865 | 1,045,997 |
| Original soft2 | 5.799 | 350,282 | 13.585 | 298,290 |
| Original soft2 + calibration | 6.112 | 330,998 | 13.895 | 292,901 |
| Factorized soft2 | 2.423 | 831,956 | 4.268 | 957,711 |
| Factorized soft2 + calibration | 2.741 | 733,723 | 4.386 | 930,059 |
| Adaptive threshold, original scores | 5.795 | 349,118 | 13.283 | 306,280 |
| Adaptive threshold, factorized FP32 core | 7.758 | 263,499 | 15.081 | 271,487 |

The calibrated factorization reduced step time by 55.2% at 1,024 and 68.4% at 2,048 relative to its original implementation. Against the hybrid it took 36.1% and 20.8% longer with cached layouts. With per-step mask rebuild those gaps were 23.5% and 19.9%. Two timing rounds are a screening measurement, particularly near the 20% boundary. At 2,048 tokens, peak allocated step memory was 421.0 MiB for calibrated factorization, 366.0 MiB for the hybrid, and 449.7 MiB for the FP32 combined control. Frame compilation took 3.90–13.24 s per case across execution modes. Kernel cache reuse affects those times. Unclamped quadrature is a dense approximation control; it has no training-kernel timing.

## Backward-kernel attribution

At B=2, H=6, N=2,048 and original D=64, the saved Gate 1 profile spent 3.744 ms of 3.943 ms aggregate GPU kernel time in the calibrated FlexAttention backward kernel. Repeating that profile against the experimental variants gave the following times. These are per-layer backward GPU kernel durations averaged over three backwards after ten warmups. Stack wall times above include additional work.

| Variant | FlexAttention backward kernel, ms | Total backward GPU kernel time, ms | Flex kernel share |
|---|---:|---:|---:|
| Mean1 | 0.294 | 0.431 | 68.2% |
| Original soft2 | 3.350 | 3.532 | 94.9% |
| Original soft2 + calibration | 3.570 | 3.768 | 94.8% |
| Factorized soft2 | 0.360 | 0.542 | 66.4% |
| Factorized soft2 + calibration | **0.356** | **0.553** | **64.4%** |
| Adaptive threshold, original scores | 3.312 | 3.494 | 94.8% |

Moving the learnable terms into Q/K cut the calibrated Flex backward kernel time about tenfold on this shape, despite widening Q/K. The controlled difference includes both the wider dot product and the changed gradient path. The profile localizes the time saving to the kernel but does not resolve individual instructions or measure atomic contention directly. This experiment uses the existing PyTorch/Triton kernels throughout. [Original profile](../backward_profile.json) · [Matched revision profile](backward_profile.json)

## Decision

- **Advance factorization as an engineering experiment.** It preserves the score and removes most of the earlier backward penalty. Retain mean1 and the hybrid as controls. For the primary calibrated stack, both cached-layout measurements exceed the plan’s 20% slowdown threshold, and the synthetic probe establishes no encoder quality advantage. **Hold the larger GPU sweep, pilot and pretraining.** A bounded next comparison would be held-out encoder Q/K/V and bidirectional recall against mean1. A meaningful quality signal would justify reconsidering the remaining runtime gap.
- **Keep the threshold as an ablation.** The positive-tail fit isolated an aligned minority, but generalized poorly across sign and population structure. For a follow-up test, fit directions and thresholds on a balanced calibration split and evaluate unseen outlier directions and frequencies. Log both slot purity and captured minority weight. Keep the temperature-only fit as an equal-parameter comparator.
- **Hold combined native BF16 for training.** Its threshold gradient misses the parity gate. The explicit FP32 core passes the numerical check and costs more than the original soft2 stack in this screen. The current evidence supports using it as a diagnostic.

## Reproduction

Run in the CUDA-enabled PyTorch 2.12 environment from the repository root. These commands write new results to temporary files.

```bash
python -m pytest -q -m 'not cuda'
scripts/test_gpu.sh python --parity-json=/tmp/revision-parity.json -rx
PYTHONPATH=src python benchmarks/threshold_probe.py --output /tmp/revision-threshold.json
scripts/bench_gpu.sh python --scope stack --batches 2 --lengths 1024 2048 \
    --variants full hybrid mean1 soft2 calibrated factorized factorized_calibrated threshold threshold_factorized_fp32 \
    --modes forward backward step step_rebuild --output /tmp/revision-stack.jsonl
PYTHONPATH=src python benchmarks/profile_backward.py \
    --variants mean1 soft2 calibrated factorized factorized_calibrated threshold \
    --output /tmp/revision-profile.json
```
