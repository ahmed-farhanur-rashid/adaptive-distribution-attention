# Gate 2 · Held-out encoder approximation and bidirectional recall

**No-go for language-model pretraining with the current adaptive pooling.** Fitted soft2 reduced full-attention approximation error against both pooling controls on every held-out article. Its benefit did not carry through to associative recall: it trailed mean1 on all three seeds, and its difference from the equal-budget fixed halves changed sign across seeds. The inexpensive next use of this implementation is as an approximation research control. This screen provides no basis for expanding training exposure or a GPU benchmark sweep.

## Frozen multilingual encoder

The experiment used a single cased multilingual DistilBERT checkpoint at revision `45c032ab32cc946ad88a166f7cb282f58c753c2e`, with all six layers, twelve heads per layer and D=64. We selected 24 Bangla and 12 English full-length articles from the November 2023 Wikipedia snapshot. Whole-article hash assignment gave 12 Bangla plus 6 English articles for fitting and the same counts for evaluation. Each input was the first 512 native WordPiece tokens including boundary tokens, the checkpoint’s supported maximum. Model weights and article text are cached outside Git. Article IDs, URLs, text and token hashes, revisions and splits are in [the document manifest](documents.json). [Checkpoint and model card](https://huggingface.co/distilbert/distilbert-base-multilingual-cased/tree/45c032ab32cc946ad88a166f7cb282f58c753c2e) · [Wikimedia dataset](https://huggingface.co/datasets/wikimedia/wikipedia/tree/b04c8d1ceb2f5cd4588862100d08de323dccfbaa)

We captured the native Q, K and V projections in evaluation mode after the model had added its learned absolute position embeddings. All methods consumed identical projected tensors. There was no additional RoPE or regional calibration. Reconstructed full MHA agreed with the native input to the output projection at every tested layer and document (maximum absolute difference **0.0**). The FP32 diagnostic used extended Q/K features and original dot-product scale for soft2. A compiled FlexAttention spot check gave relative L2 **2.91×10⁻⁷** against those dense diagnostic scores' output. Loading the base encoder from its masked-LM checkpoint omitted the unused vocabulary head.

For each of the 72 layer/head combinations, the compressor direction and bounded temperature were fitted only on calibration articles. Five shuffled passes gave 90 Adam updates per layer, lr 0.05, with a head-normalized squared error objective. The final fitted temperatures ranged from 2.40 to 3.81. Evaluation began after freezing the compressors. All compressed variants had the same exact local coverage (L=64, R=1). Half2 summarized each contiguous 32-token half separately; soft2 and half2 both supplied two far slots per block with log-mass corrections. The reference quadrature used the fitted soft2 direction and unclamped skew. [Fitted parameters and losses](encoder_fit.json)

### Output agreement and far attention

Relative L2 is the norm of the output difference divided by the norm of the full output over selected queries and value dimensions, computed within each document/layer/head. Cosine and absolute far-probability error are means over selected queries. We average eligible layer/heads within a document, then weight documents equally within each language. High-far selects exact full-attention far mass above 0.5, independently for each query and head. It includes 210,855 of 442,368 Bangla query/head/layer observations and 110,786 of 221,184 English observations. Empty head strata are omitted.

| Method | Bangla L2 | Cosine | Far mass MAE | English L2 | Cosine | Far mass MAE |
|---|---:|---:|---:|---:|---:|---:|
| Full MHA | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| Block-local | 0.6118 | 0.9474 | 0.4379 | 0.6305 | 0.9396 | 0.4509 |
| Mean1 | 0.5426 | 0.9611 | 0.2702 | 0.5639 | 0.9517 | 0.2952 |
| Fixed halves | 0.5374 | 0.9616 | 0.2623 | 0.5588 | 0.9523 | 0.2875 |
| Factorized soft2 | 0.5255 | 0.9635 | 0.2565 | 0.5465 | 0.9549 | 0.2815 |
| Unclamped quadrature | 0.5043 | 0.9653 | 0.2394 | 0.5279 | 0.9570 | 0.2630 |

**High-far queries only**

| Method | Bangla L2 | Cosine | Far mass MAE | English L2 | Cosine | Far mass MAE |
|---|---:|---:|---:|---:|---:|---:|
| Full MHA | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 1.0000 | 0.0000 |
| Block-local | 1.2292 | 0.9013 | 0.6980 | 1.2627 | 0.8925 | 0.6988 |
| Mean1 | 1.1429 | 0.9163 | 0.4957 | 1.1783 | 0.9051 | 0.5086 |
| Fixed halves | 1.1333 | 0.9171 | 0.4844 | 1.1686 | 0.9060 | 0.4972 |
| Factorized soft2 | 1.1195 | 0.9194 | 0.4756 | 1.1543 | 0.9091 | 0.4893 |
| Unclamped quadrature | 1.0896 | 0.9219 | 0.4501 | 1.1266 | 0.9122 | 0.4622 |

**Paired relative L2 differences.** Negative favors soft2. Intervals are the 2.5th and 97.5th percentiles of 5,000 paired whole-document bootstrap resamples within language. The head and query counts are repeated measurements within articles.

| Language | Queries | Soft2 − mean1 [95% interval] | Soft2 − half2 [95% interval] |
|---|---|---:|---:|
| bn | all | -0.0171 [-0.0182, -0.0162] | -0.0119 [-0.0125, -0.0113] |
| bn | high_far | -0.0234 [-0.0254, -0.0218] | -0.0138 [-0.0145, -0.0130] |
| en | all | -0.0174 [-0.0188, -0.0160] | -0.0123 [-0.0137, -0.0107] |
| en | high_far | -0.0240 [-0.0262, -0.0219] | -0.0143 [-0.0159, -0.0126] |

On all queries, soft2 assigned mean far probability 0.1814 in Bangla and 0.1694 in English, against full-MHA means of 0.4379 and 0.4509. In the high-far stratum full MHA averaged about 0.698 in both languages, while soft2 averaged 0.2224 and 0.2095. Adaptive pooling recovered some far probability and still substantially underweighted that region. Quadrature had the smallest aggregate approximation error among the compression controls. Its extrapolating, reference-only construction has no recall or training-speed result here.

### Layers, heads and slots

| Layer (zero-based) | Bangla mean1 | Half2 | Soft2 | English mean1 | Half2 | Soft2 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.2263 | 0.2229 | 0.1907 | 0.2562 | 0.2517 | 0.2153 |
| 1 | 0.4323 | 0.4295 | 0.4114 | 0.4733 | 0.4719 | 0.4543 |
| 2 | 0.5856 | 0.5796 | 0.5711 | 0.6116 | 0.6054 | 0.6003 |
| 3 | 0.6297 | 0.6215 | 0.6167 | 0.5824 | 0.5748 | 0.5716 |
| 4 | 0.8985 | 0.8897 | 0.8867 | 0.9555 | 0.9473 | 0.9437 |
| 5 | 0.4835 | 0.4812 | 0.4766 | 0.5044 | 0.5018 | 0.4939 |

After averaging documents within each head, soft2 beat mean1 in all 72 heads in both languages. It beat half2 in 49/72 Bangla heads and 48/72 English heads. Across document/layer/head observations, soft2 L2 median/p90/max were 0.451/0.975/3.747 in Bangla and 0.497/1.029/1.971 in English. The smaller slot represented 47.2% of block mass on average in both languages. Soft2 key-centroid separation averaged 0.591 and 0.594 times within-block key RMS dispersion. No tested blocks crossed the prespecified collapse threshold of 0.1 or the slot-mass threshold of 1%. The poor high-far approximation coexists with distinct, populated slots. [Raw document/layer/head metrics](encoder_heads.jsonl.gz) · [Individual head distributions](encoder_layer_heads.jsonl.gz) · [Language summaries and paired deltas](encoder_summary.json)

## Supervised associative recall

A memory token carries two categorical fields, key and value; a query token contains just the key. The classifier predicts the value among 32 labels. Candidate keys and values are distinct within an episode. All candidates are randomly placed on the same side of the query in the same distance band, so target position, side, number of candidates and distance band cannot identify the matched value. Validation and test use disjoint key/value pairs from training and from each other, while all individual keys and values occur in training. To enforce this, each episode draws from one randomized key group and a split-specific value palette. This deliberately tests compositional generalization and induces a shift in label support conditional on key group. A model relying solely on training-group label priors can score below uniform chance. An unconditional random label scores 3.125%; uniformly selecting one of the visible candidate values scores 25% with three distractors and 12.5% with seven. The paired swap exchanges two values while holding all keys and positions fixed.

All arms use sequence length 128, width 64, two heads, three pre-norm layers, FFN 128, identical initial common weights, batches, fused AdamW, and terminal checkpoints. The same 133,030 parameters were allocated in every model. Soft2 actively uses 133,030; the controls use 132,832 and carry the same 198 split parameters frozen and unused. Standalone SWA uses width 16, allowing movement of at most 24 tokens over three layers. Block-local connectivity alone would reach at most 31 tokens at L=8, R=1. The target is always at least 40 tokens away. Hybrid uses SWA, SWA, then full MHA. Pooling arms use the same block layout, log mass and no regional calibration. All arms omit positional embeddings in this content-only task. Adaptive threshold stayed disabled.

The first full-MHA validation screen at 600 steps scored 72.27%, below the 75% overall criterion. All strata cleared 60%. Its test set was never scored. One recorded budget amendment doubled the common budget, with no change to the architecture, optimizer or acceptance criteria. The full-MHA retry at 1,200 steps scored 79.79% validation, with the lowest stratum at 74.22%. Seed 17 completed all six arms before seeds 23 and 37. All final arms received 38,400 examples per seed (1,200 updates), and all used the same 1,024 final test examples. The full held-out answers were scored only at the final checkpoint. [Initial screen](screen_600/recall_17_full.json) · [Protocol and budget amendment](PROTOCOL.md)

| Method | Seed 17 % | Seed 23 % | Seed 37 % | Mean ± seed SD % | Swapped % | Steady train s | Total train s | Peak allocated / reserved MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full MHA | 77.25 | 82.52 | 81.54 | 80.44 ± 2.81 | 81.28 | 2.34 | 3.46 | 94.3 / 106.0 |
| SWA | 0.00 | 0.00 | 0.00 | 0.00 ± 0.00 | 0.00 | 2.21 | 4.88 | 140.6 / 152.0 |
| SWA / SWA / full | 99.22 | 100.00 | 56.25 | 85.16 ± 25.04 | 85.45 | 2.31 | 4.70 | 132.8 / 152.0 |
| Mean1 | 11.23 | 12.01 | 10.84 | 11.36 ± 0.60 | 9.99 | 2.34 | 6.05 | 144.2 / 186.0 |
| Fixed halves | 11.33 | 13.09 | 9.28 | 11.23 ± 1.91 | 10.58 | 2.39 | 6.45 | 99.6 / 108.0 |
| Factorized soft2 | 10.55 | 11.72 | 9.28 | 10.51 ± 1.22 | 10.38 | 3.26 | 8.22 | 150.0 / 188.0 |

Steady training covers updates 2–1,200 with data generation and transfers. Total training includes model/layout setup, compilation and the first update, averaged over seeds. Peak VRAM is the maximum across seeds during training. All cases fit the 150 s steady-training cap. Persistent compiler caches were available. The hybrid had substantial seed variation. SWA scored zero on these pair-disjoint labels with all candidate memories outside its receptive field. The pooled models also fell below the candidate-choice baseline. The causal mechanism for their failures has not been identified.

### Held-out accuracy by stratum

Each cell is accuracy in percent across three seeds on the same 128 test items in the stratum. Direction locates the memories relative to the query.

| Side | Distance | Distractors | Full | SWA | Hybrid | Mean1 | Half2 | Soft2 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| right | 40–63 | 3 | 79.7 | 0.0 | 89.6 | 11.2 | 11.5 | 9.1 |
| right | 40–63 | 7 | 81.0 | 0.0 | 80.2 | 10.2 | 10.4 | 8.9 |
| right | 64–95 | 3 | 82.6 | 0.0 | 91.1 | 12.0 | 13.3 | 14.1 |
| right | 64–95 | 7 | 76.6 | 0.0 | 82.3 | 10.9 | 10.7 | 8.6 |
| left | 40–63 | 3 | 83.9 | 0.0 | 88.8 | 15.1 | 12.8 | 10.7 |
| left | 40–63 | 7 | 83.1 | 0.0 | 79.9 | 7.6 | 8.1 | 9.4 |
| left | 64–95 | 3 | 79.9 | 0.0 | 87.8 | 13.8 | 12.0 | 13.8 |
| left | 64–95 | 7 | 76.8 | 0.0 | 81.5 | 10.2 | 11.2 | 9.6 |

Soft2 minus mean1 averaged **−0.85 percentage points**, with per-seed differences −0.68, −0.29 and −1.56. Soft2 minus fixed halves averaged **+0.23 points**, with differences +1.07, −0.39 and 0.00. The paired test-item 95% intervals conditional on these three seeds were [−1.99, +0.29] and [−0.78, +1.24] points. These intervals use common item resamples across seeds. Three training seeds and one fixed item set limit precision. [Per-seed files, stratum counts and predictions](recall_summary.json) · [Exact held-out stimuli and swap positions](recall_test_cases.jsonl.gz)

## Scope and reproducibility

The sample consists of convenience-selected Wikipedia prefixes from one snapshot, one pretrained encoder, and its native 512-token context. The model itself was pretrained on multilingual Wikipedia: “held out” means held out from compressor fitting, and historical encoder-pretraining overlap is unknown. The synthetic recall task uses co-located key/value fields, one sequence length and a fixed partition scheme. It measures learned content binding under these conditions. The study supports the no-go decision for the current proposal; it does not estimate downstream Bangla task quality.

The initial combined CUDA regression run exhausted Dynamo’s eight static-graph cache entries. Isolating the partial-half case then exposed an Inductor flexible-layout lowering assertion on its slot masses. Fixed-half masses are counts, so the final implementation reads them from the prepared layout and masks empty halves there. The fixed-half recall arm was remeasured on all three seeds after this change. The initial measurements are retained separately. No previous Gate 0, Gate 1 or revision outputs were edited.

**Reproduce** from the repository root on the CUDA-enabled PyTorch 2.12 environment. Install the optional `gate2` and `test` dependencies if needed. External downloads are restricted to the model and bounded article sample. Use a new output directory for new measurements. The downloader checks the tracked document manifest. The first command that runs the 600-step screen may exit with the documented screening failure.

```bash
export PYTHONPATH=src
export TORCHINDUCTOR_COMPILE_THREADS=3
export TORCHINDUCTOR_CACHE_DIR=/tmp/ada-inductor-$UID
export TRITON_CACHE_DIR=/tmp/ada-triton-$UID
python benchmarks/gate2_data.py --cache /tmp/ada-gate2
python benchmarks/gate2_encoder.py --cache /tmp/ada-gate2 --output /tmp/ada-gate2-run
python benchmarks/gate2_recall.py --steps 600 --screen-only --output /tmp/ada-gate2-screen600
python benchmarks/gate2_recall.py --steps 1200 --output /tmp/ada-gate2-run
python benchmarks/gate2_summary.py --output /tmp/ada-gate2-run
python -m pytest -q -m 'not cuda'
scripts/test_gpu.sh python --parity-json=/tmp/ada-gate2-parity.json -rx
```

The raw recall files follow `recall_<seed>_<variant>.json`. They include the matched labels, predictions, validation/test counts, swap accuracy, loss trace, compile/first-step time, training/evaluation time, and memory peaks. The encoder files include fitted directions and temperatures, per-head observations, and document-level paired estimates. [Run provenance](provenance.json)
