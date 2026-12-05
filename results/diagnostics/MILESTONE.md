# Seed-17 diagnosis of ADA associative recall

**Recommendation: shelve the current ADA design as a candidate for encoder pretraining.** A frozen model that had learned retrieval lost that ability when distant keys and values were pooled. Restoring the exact target alone recovered its accuracy. In the models trained with pooling, the far region often received most of the attention, yet little reached the correct value. These models also failed on fresh examples drawn from the training distribution. The findings implicate both the loss of a separately addressable key–value pair and difficulty learning retrieval through the pooled representation at this budget. The earlier improvement in frozen encoder approximation remains a valid, narrower result. [Gate 2 milestone](../gate2/MILESTONE.md) · [Gate 2 fixed-halves erratum](../gate2/ERRATUM.md)

## Retrieval on fresh and unseen assignments

Each column evaluates 1,024 matched episodes. “Fresh” draws new episodes using the original training key–value palettes. “Pair-disjoint” uses the exact archived Gate 2 episodes, whose key–value pairs were excluded from training. Each has equal numbers of four- and eight-candidate episodes. Random selection among visible values averages 18.75% accuracy. Random selection among all 32 output labels averages 3.125%.

| Trained attention | Fresh accuracy | Pair-disjoint accuracy | Cross-entropy, fresh / disjoint | Mean predicted probability of correct label, fresh / disjoint |
|---|---:|---:|---:|---:|
| Full MHA | 100.00% | 75.49% | 0.006 / 1.062 | 99.39% / 70.68% |
| Mean1 | 11.04% | 8.01% | 2.666 / 3.024 | 7.83% / 7.17% |
| Factorized soft2 | 9.86% | 10.45% | 2.723 / 3.048 | 7.21% / 7.22% |
| Calibrated factorized soft2 | 8.40% | 7.71% | 2.766 / 3.479 | 6.82% / 5.85% |

These are compiled BF16 predictions from the four diagnostic fits. Full MHA learned the training distribution and lost 24.51 points on unseen pairs. For all three pooled models, accuracy was already below the visible-candidate baseline on fresh episodes. Their mean sampled minibatch losses over the last four recorded points were 2.657 (mean1), 2.721 (soft2) and 2.769 (calibrated), against 0.008 for MHA. This identifies a learning failure at 1,200 updates. It leaves open whether a different optimization regime could learn to use the same summaries.

Calibration reduced pair-disjoint accuracy by **2.73 percentage points** relative to soft2 (paired item-bootstrap 95% interval **−4.39 to −1.07**). On fresh episodes the difference was −1.46 points (−3.03 to +0.10). These intervals condition on this one fit per arm. [Paired estimates, counts and losses](summary.json)

## Where the query's attention went

The table averages the two final-layer heads and the 1,024 pair-disjoint items. The raw probes contain separate values for each head in all three layers on both splits. Far mass includes all distant blocks. Target-block mass includes every original position in the block containing the answer. Target-value mass is the direct attention coefficient on the source position carrying the unique correct value. For pooled slots we distribute each slot's attention back over its constituent value vectors in proportion to their normalized pooling coefficients. The final column averages each query/head's fraction of attention on candidate positions that reaches the correct candidate. These measure direct attention at a layer; earlier mixing, the residual stream and classifier also influence predictions.

| Attention | Far mass | Target-block mass | Target-value mass | Correct share among candidates |
|---|---:|---:|---:|---:|
| Full MHA | 67.21% | 43.52% | 39.71% | 70.89% |
| Mean1 | 77.15% | 6.71% | 0.84% | 19.37% |
| Factorized soft2 | 81.26% | 10.86% | 0.79% | 19.43% |
| Calibrated factorized soft2 | 57.01% | 4.22% | 0.51% | 19.19% |

Soft2 routed more attention into the target block than mean1, yet its coefficient on the correct value was slightly smaller. The target sent **90.14%** of its membership to its preferred slot, on average. Even in the slot where the target had its largest normalized value coefficient, it contributed only **24.95%** of the centroid. Once the query weighted the two slots, the target received **8.28%** of the attention reaching its block. Mean1 gave it exactly one eighth. Calibrated soft2 had **89.22%** preferred-slot assignment and **24.33%** best-slot contribution. The query's learned far-minus-local offset averaged −1.11 logits in the final layer. Calibration reduced distant mass, target-block mass, target-value mass **and** retrieval accuracy in this fit.

The pattern was present before the final layer. On pair-disjoint episodes, layer 1/2/3 target-value masses were **38.40 / 23.27 / 39.71%** for full MHA, **1.03 / 0.78 / 0.84%** for mean1, **1.57 / 1.59 / 0.79%** for soft2, and **1.77 / 0.88 / 0.51%** for calibrated soft2. [Full MHA probe](probe_full.json) · [Mean1 probe](probe_mean1.json) · [Soft2 probe](probe_soft2.json) · [Calibrated soft2 probe](probe_soft2_calibrated.json)

## Frozen-weight interventions

The dense instrument evaluates the same terminal parameters in FP32. “Native” uses each model's ordinary attention. “Exact target” preserves that memory's exact K and V in all three layers whenever it would be pooled. It removes the token's contribution from each slot, renormalizes the remaining members, and gives the raw token unit mass under the existing far-region offset. Local attention sees it exactly once as usual. “Exact distractor” performs the identical intervention on the designated distractor from the same episode, side and distance band. “95% far” fixes every row/head's far mass at 0.95 while preserving the within-region odds in that row. None of these interventions uses gradient updates.

| Frozen model and evaluation split | Native | Exact target | Exact distractor | 95% far |
|---|---:|---:|---:|---:|
| Mean1, fresh | 11.13% | 15.43% | 10.06% | 7.52% |
| Mean1, pair-disjoint | 8.20% | 13.77% | 8.89% | 8.40% |
| Soft2, fresh | 9.86% | 13.48% | 8.30% | 8.20% |
| Soft2, pair-disjoint | 10.45% | 13.48% | 10.55% | 9.08% |
| Calibrated soft2, fresh | 8.11% | 10.06% | 6.74% | 7.62% |
| Calibrated soft2, pair-disjoint | 7.81% | 11.52% | 8.69% | 9.47% |

Preserving the target helped every pooled model on both splits. Soft2 gained 2.93 points over the exact-distractor control on unseen pairs (95% interval +1.56 to +4.39) but still retrieved only 13.48%. Forcing far mass to 95% lowered soft2 accuracy by 1.37 points (−2.64 to −0.10). Calibrated soft2 gained 1.66 points (+0.59 to +2.83) from that intervention on unseen pairs, reaching 9.47%. Thus regional weighting mattered for the calibrated fit, and correcting it alone left most retrieval failures intact.

### Positive control with a working retrieval model

We also froze the already-trained full-MHA solver and changed only its attention operator at inference. The mean1 substitution has zero trainable pooling parameters. The target and distractor interventions use the same code as above.

| Split | Original exact MHA | Substitute mean1 | Mean1 with exact target | Mean1 with exact distractor |
|---|---:|---:|---:|---:|
| Fresh | 100.00% | 4.79% | 99.90% | 4.20% |
| Pair-disjoint | 75.39% | 0.10% | 76.17% | 0.10% |

On unseen pairs, preserving the target improved accuracy by **76.07 points** over preserving a distractor (95% interval +73.34 to +78.71). The target oracle finished within **+0.78 points** of the unmodified dense solver (−0.78 to +2.34). Its final-layer direct coefficient on the correct value rose from **0.41%** under mean1 to **44.0%**; preserving a distractor left it near **0.3%**. This isolates a compression bottleneck in a model that could already bind keys to values. The smaller rescue in models trained with pooled attention indicates that their learned weights also failed to exploit an exact target effectively. The oracle is told the target's position. It establishes a mechanism and supplies no deployable routing rule. The positive control directly tests mean1 substitution; the soft2 evidence comes from its separately trained model and paired interventions. [Frozen full-MHA positive control](probe_full_weights_mean1.json)

## Budget, precision and reproduction

Only the four requested arms were fitted, with seed 17, training RNG 3017, 1,200 updates and 38,400 supervised episodes per arm. All use the Gate 2 optimizer and initial shared weights, three layers, two heads, width 64, length 128, batch 32, block size 8 and radius 1. There is no positional signal. Adaptive thresholds were disabled. Calibration adds 780 trainable parameters across three layers. Fresh evaluation uses independent RNG 62017. Item intervals are percentile intervals over 5,000 paired resamples, seed 1701. Accuracy comparisons use identical episodes. No tuning or checkpoint selection was performed.

| Arm | Trainable parameters | Setup, compile and first step (s) | Remaining training (s) | Peak allocated MiB |
|---|---:|---:|---:|---:|
| Full MHA | 132,832 | 7.27 | 2.28 | 139.7 |
| Mean1 | 132,832 | 10.17 | 2.36 | 144.2 |
| Factorized soft2 | 133,030 | 12.84 | 2.98 | 150.3 |
| Calibrated factorized soft2 | 133,810 | 12.52 | 3.23 | 155.4 |

All four compiled training runs completed on the RTX 5070 Ti with PyTorch 2.12.0+cu130. The Gate 2 archive contained metrics and predictions only, so these terminal weights were fitted for instrumentation and saved locally. The new matched seed-17 fits differ from the archived numerical trajectories. Archived versus current pair-disjoint accuracies were 77.25% versus 75.49% for MHA, 11.23% versus 8.01% for mean1, and 10.55% versus 10.45% for soft2. The cause of this variation was not isolated. All interventions here use the same weights within an arm. Dense FP32 and compiled BF16 predicted the same class on 97.85–100% of episodes across arms and splits, with aggregate accuracy differences at most 0.30 points. The 43 CPU regression tests passed, including five new tests for archived episode identity, common initialization, attention parity, coefficient reconstruction and exact-token accounting. The 16 CUDA-marked regression cases were deselected in this diagnostic test run. The actual fits and frozen probes ran on CUDA. [Recorded protocol](PROTOCOL.md) · [Training traces and checkpoint hashes for full](fit_full.json), [mean1](fit_mean1.json), [soft2](fit_soft2.json), [calibrated soft2](fit_soft2_calibrated.json)

From the repository root, use the project CUDA environment and a **new output and checkpoint directory** for an independent reproduction. For an analysis-only replay of the saved fits, copy the four fit JSON files to a new output directory, keep the original checkpoint directory, and start with the probe command. The per-item predictions, cross-entropies, probabilities and per-layer/head means are already archived beside this report.

```bash
export PYTHONPATH=src TORCHINDUCTOR_COMPILE_THREADS=3
export TORCHINDUCTOR_CACHE_DIR=/tmp/ada-inductor-$UID TRITON_CACHE_DIR=/tmp/ada-triton-$UID
out=/tmp/ada-diag-reproduction
weights=no-upload/diagnostic-reproduction
.venv/bin/python benchmarks/diagnose_recall.py fit --output "$out" --checkpoints "$weights"
.venv/bin/python benchmarks/diagnose_recall.py probe --output "$out" --checkpoints "$weights"
.venv/bin/python benchmarks/diagnose_recall.py solver-control --output "$out" --checkpoints "$weights"
.venv/bin/python benchmarks/summarize_diagnosis.py --output "$out"
.venv/bin/python -m pytest -q -m 'not cuda'
```

One training seed and a small synthetic task limit generalization. The evidence supports ending the current pretraining proposal: exact binding was decisive for the learned solver, extra far mass did little, and the adaptive pool never approached the visible-candidate baseline. The existing reference implementations and frozen encoder measurements remain available for comparative research.
