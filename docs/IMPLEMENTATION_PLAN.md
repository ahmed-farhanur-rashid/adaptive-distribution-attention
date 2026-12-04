# ADA — implementation and research validation plan

**Version:** 0.1 · 4 December 2026  
**Owner:** Farhan  
**Status:** Research hypothesis; neither novelty nor performance is established.  
**Target:** Language-agnostic, fully bidirectional encoder attention, trained from scratch on a single RTX 5070 Ti (16 GB VRAM).

## Read this first: scope and instructions for Codex

Create a separate local Git repository called `ada-attention` (recommended working name). Do NOT refactor the existing Bangla encoder or start full pretraining yet. This repository is an attention research laboratory, not a second full trainer. Keep the implementation independent of language, tokenizer, ELECTRA, and Hugging Face model classes. The existing Bangla project will consume the validated module later.

**First Codex milestone:** create the project skeleton; implement the dense mathematical reference and stable ADA pooling; write and run correctness tests; implement the conventional MHA/SWA references; record results. Then implement and test FlexAttention on the actual GPU. Do not silently substitute algorithms or claim speedups from FLOP estimates. Only proceed to the pilot-training milestone after correctness and performance evidence is available. Ask Farhan before launching long GPU jobs.

### Constraints and objectives

- RTX 5070 Ti, 16 GB; prioritize BF16, ordinary tensor operations, static shapes, and efficient backward passes.
- Final Bangla discriminator: under 250M parameters, 48,000-token vocabulary, approximately 10B unique corpus tokens available. No assumptions about how many training passes are affordable.
- Original hybrid baseline: 1024-token maximum context, 512-token total local window. ADA should also be benchmarked at longer contexts, without committing to a long-context full pretraining run.
- No Mamba, GDN, recurrent state, dynamic top-k sparse routing, custom CUDA extension, or large materialized attention score matrices in the training path.
- Prefer `torch.compile` with existing FlexAttention/Triton backend. Handwritten Triton is an optimization milestone, not a prerequisite.
- ADA must produce one representation per original input token. No token dropping, downsampling of queries, or changes to the FFN.
- Goal: improve quality **at matched compute/time** relative to strong bidirectional attention baselines, or reduce training/inference cost at statistically comparable quality. Do not promise SOTA.

## 1. Research question and proposed contribution

Can exact local attention combined with compact, content-dependent distant key/value representatives and query-dependent region-size calibration replace alternating full and sliding-window attention in a bidirectional encoder?

ADA = **Adaptive Distribution Attention**, working title. It has three components:

1. Exact local attention: preserve detailed token interactions near each query.
2. Distribution-aware compressed global context: use a small set of paired key/value representatives for each far block, rather than a single unweighted average.
3. Adaptive regional calibration: account for the original population represented by each compressed slot and learn how much the larger distant region should compete with nearby tokens.

The initial full model should use **pure ADA**, not presume that periodic dense MHA is mandatory. A hybrid with rare full-attention layers is a contingency to test if pure ADA loses critical global details.

Do not call this a fundamentally unprecedented architecture: local + compressed global context, learned pooling, and multiplicity-corrected attention already exist. The narrower contribution is the specific mass-conserving multi-representative compressor plus query-dependent size correction in a unified bidirectional softmax, its compute/quality trade-off, and a controlled encoder pretraining study. This combination still requires further novelty verification. If stable pooling alone is not novel enough or calibration confers no benefit, report that and revise rather than overclaim.

## 2. Fixed v0 specification

### 2.1 Notation and tensors

Let B = batch size, H = number of heads, N = padded sequence length, D = head dimension, L = block length, S = representatives per block, R = block radius. Use `block_size` in code to avoid confusing B and L.

- Q, K, V: `[B,H,N,D]`; one shared normal QKV projection and output projection per layer, as in MHA.
- `valid`: `[B,N]` Boolean; `doc_id`: `[B,N]` integer; `position`: `[B,N]` integer. Initially support one document per row with padding. Real document packing is a later phase.
- For the prototype pad N to a multiple of L. Padded tokens are never attended to and do not contribute to any pooling statistics. Output padded query rows are exactly zero. Use a safe dummy key for an otherwise empty attention row if the backend requires it, then zero the result.
- Compression produces Kc, Vc `[B,H,ceil(N/L),S,D]` and mass `[B,H,ceil(N/L),S]`. Flatten slots in block-major order. Retain original K/V separately.
- Default L=64, S=2, R=1, D=64. The exact region is the query's own block and the preceding/following R blocks, clipped to the document. Interior local coverage is `(2R+1)L=192`, with block-aligned boundaries. This is deliberately block-regular, not a perfectly symmetric token-centered window. For wider local coverage test R=3 (448 tokens) later. Do not describe this as 512-token exact SWA.

Each query attends to all valid raw tokens of its local blocks plus all valid representative slots of blocks outside its local region **within the same document**. Exclude the corresponding summaries of local blocks (no duplicate accounting). A far block is represented once, at one resolution. Keep the mask static for a given single-document layout. No top-k selection or Python loops over queries in the optimized path.

### 2.2 Stable compressor — default implementation (`soft2`)

Use a bounded, differentiable, two-slot weighted pooling compressor as the stable baseline/proposed implementation. It is not the original skewness quadrature and must not be presented as exact higher-moment matching. Its advantages are mass conservation, key/value correspondence, centroids inside the convex hull, and stable gradients.

For each head and block with m valid tokens:

1. Project each **unrotated** key to scalar `z_j = dot(k_j,u_h)/sqrt(D)` using a learned direction per head. Initialize u with nonzero random entries. Center z within the block and optionally standardize with FP32 variance + epsilon; use the same fixed configuration across experiments. Default: standardize, epsilon 1e-5.
2. Soft-split into two complementary assignment weights: `a_j = eps + (1-2*eps)*sigmoid(tau_h*z_j)`; slot weights are `a_j` and `1-a_j`. Use eps=1e-4, bounded positive tau_h (e.g. 0.5 to 4), initialized near 1.5. Multiply assignments by valid-token mask.
3. Compute mass of slot s: `m_s = sum_j a_js`. Then `k_s = sum_j a_js*k_j/m_s` and `v_s = sum_j a_js*v_j/m_s`. Use identical assignments for keys and values. All reductions in FP32; cast centroid vectors back to Q/K/V dtype. Mask empty blocks, and use safe denominators for them.
4. Store mass in FP32, not integer count. For a nonempty block `sum_s m_s=m` and `sum_s m_s*k_s=sum_j k_j` (also for V), up to floating point error. Slot keys and values are convex combinations. Different heads can learn different split directions.

For S=1, mean pooling is the comparator. Implement general S as optional future work with per-head softmax assignments over S slots; do not vary S in the first screen. A nearly constant direction can produce two redundant slots; monitor slot masses and centroid separation. No auxiliary balancing loss in v0. Soft splitting does not guarantee preservation of a rare token or arbitrary covariance; assess this empirically.

### 2.3 Original DPA quadrature — separate experimental compressor (`quadrature2`)

This preserves the prior mathematical proposal, rather than quietly replacing it entirely. Implement in the dense reference and run numerical tests; promote to compiled GPU experiments only if it is stable and beats `soft2` at equal slot count. It is a classical 2-node Gaussian quadrature rule, not a new quadrature formula.

For valid tokens of a block, use means mu_K and mu_V. Let z be the centered standardized projection of K on u (unit variance in the nondegenerate unclamped reference). Compute `a_K=mean(z*(K-mu_K))`, `a_V=mean(z*(V-mu_V))`, and `gamma=mean(z**3)`. Let `t_plus=(gamma+sqrt(gamma**2+4))/2`, `t_minus=(gamma-sqrt(gamma**2+4))/2`, `p_plus=-t_minus/(t_plus-t_minus)`, `p_minus=1-p_plus`. Two keys and values are `mu_K+t_s*a_K`, `mu_V+t_s*a_V`; masses `m*p_s`.

Use stable FP32/FP64 computations, fallback to identical mean representatives of mass m/2 in near-zero variance blocks. For GPU candidate clamp gamma (default initial trial [-4,4]), test sensitivity, and log clipping frequency and extrapolated norms. Clamping forfeits exact matching of the original skewness. The representation can extrapolate beyond the actual data. In FP64 with no clamp and nonzero projection, the formula exactly reproduces a two-population point-mass joint K/V example; not a guarantee for real high-dimensional blocks. In that case, two points match 1D mean, variance and skewness and recover the two actual joint representatives. Do not claim full covariance is preserved. Do not use a real eigen-decomposition, per-query PCA or iterative clustering in training.

### 2.4 Positional handling (one consistent dot product)

- Apply standard RoPE to Q and original raw K with the actual per-document token position.
- Pool K **before** RoPE. Rotate each compressed key at its block's representative location (default midpoint of valid positions), using the same shared frequency basis and Q rotation. For a reference, allow no-RoPE everywhere to verify semantic and mass identities, and optionally disable RoPE on all keys/queries in an ablation.
- Add an optional small signed block-relative distance bias for summaries only; default off for first experiments. Using unrotated summary K against a differently rotated Q is not a clean alternative to common RoPE. If testing a separate unrotated far branch, use matching unrotated Q and merge local/global outputs with log-normalizers; that changes the implementation and is not v0.
- Reset position per document; avoid mixing rotated keys across positions. Compressed positions are approximate and fine-grained far ordering is a known limitation. Test that translating positions consistently (where appropriate) preserves scores.

### 2.5 Calibrated unified softmax

For a visible raw token j, mass m_j=1; for a visible compressed slot j, mass m_j as above. Define r as LOCAL or FAR, and C_r as the **number of original valid tokens** in the whole visible region (not number of summary slots). For a query i and head h:

```
base_score = dot(q_i, k_j)/sqrt(D)
score = base_score + log(m_j) - alpha_ih * log(max(C_r,1)) + bias_ih,r
output_i = softmax(scores over union of visible raw and summary entries) @ values
```

- `alpha_ih` in [0,1], learned from input query representation. Use a small per-head scalar projection (e.g. projection of normalized input to H scalars followed by sigmoid), zero weight init, bias -4 (~0.018). `bias_ih,LOCAL=0`; `bias_ih,FAR` from another per-head scalar projection, zero initialized, optionally bounded (e.g. 2*tanh(raw)). Both projections are tiny. Bias and alpha apply consistently to raw and summary regions; C_LOCAL/C_FAR are determined from masks/document lengths.
- `alpha=0, bias=0` is exact no-calibration ablation **with** multiplicity correction. Never conflate mass correction and regional calibration. The log-mass term preserves multiplicity if identical entries are compressed, while the learnable region-size correction intentionally changes the local/far attention prior.
- `alpha=1, bias=0`, equal raw scores within both nonempty regions => equal summed probability per region, regardless of sizes. If the same set of tokens is uniformly replicated within one region and its content scores fixed, the regional log-count correction with alpha=1 makes that region's contribution invariant (subject to unchanged region membership/positions). This is a mathematical toy property, not proof of better language understanding. Alpha=0 reduces to the approximate unified ordinary softmax.
- If C_FAR=0, all visible tokens are local, and the calibration shift is identical across keys; output equals standard local MHA. If each block contains homogeneous identical keys, and RoPE and position bias are off, the compressor matches the corresponding full-attention contribution using mass correction. With arbitrary heterogeneous tokens it is approximate.
- No negative probabilities, no second attention map, no explicit background subtraction in v0. The optional contrastive extension is deferred until the core mechanism passes; it would confound the novelty study otherwise.

### 2.6 Layer schedules

- `full`: full bidirectional MHA at every layer.
- `swa`: exact centered bidirectional sliding window, width defined explicitly (512 total for target baseline; include self; handle edges).
- `hybrid`: global every third layer, other layers SWA; record exact schedule including first and final layers.
- `ada`: ADA every layer (PRIMARY hypothesis).
- `hybrid_ada`: optional periodic exact MHA, e.g. global last and every eighth layer if sufficient depth; for 8-layer pilot start with last layer only. Do not keep global frequency identical to baseline and claim cost savings; ADA is more expensive than an otherwise identical local-only layer. Compare both matched-window and matched-score-budget setups.

Theoretical raw score count for an interior query is W+S(N-W)/L where W is block-aligned local coverage. At fixed L and S, asymptotic complexity still has an N² term with smaller constant. Do NOT claim linear attention. Score counts are not wall-clock speed; GPU tiles, compression reductions, BF16/FP32 conversions, FFN, projections and objectives affect actual throughput. Dense FlashAttention can win at short N.

## 3. Repository layout and API

Create a new local repo (private initially if using remote hosting). A suggested tree:

```
ada-attention/
  README.md                     # setup, mechanism, runnable commands, current status
  pyproject.toml                # minimal dependencies, Python version, pytest markers
  .gitignore                    # checkpoints, caches, data, local env, generated logs
  docs/
    IMPLEMENTATION_PLAN.md       # copy this document
    design.md                   # frozen equations, version and changes
    related_work.md             # precise claims and verified sources
    experiment_protocol.md      # hypotheses, metrics, budgets pre-registered
  src/ada_attention/
    __init__.py
    config.py                   # dataclass and validations
    pooling.py                  # soft2, mean1, quadrature2 reference
    masking.py                  # valid tokens, document isolation, block indices
    position.py                 # shared RoPE, compression centers
    reference.py                # FP32/FP64 dense correctness implementation
    flex.py                     # sparse implementation, compiled backend
    attention.py                # nn.Module, identical QKV/output interface
    baselines.py                # full, SWA, LongT5-inspired, pool controls
  tests/
    test_pooling.py
    test_reference.py
    test_masks.py
    test_gradients.py
    test_compile_cuda.py
    test_packing.py
  benchmarks/
    bench_attention.py          # independent GPU microbench
    bench_block.py              # full transformer block incl FFN
    approximation.py            # dense vs compressed outputs
    synthetic_recall.py         # controlled retrieval tasks
  experiments/
    configs/                   # versioned YAML/JSON
    train_pilot.py              # only after gates; reuse existing harness if possible
    evaluate.py
  scripts/
    check_env.py
    summarize_results.py
  results/                      # small machine-readable summaries only, not raw corpora
```

Minimal functional API (use clear types/docstrings; adjust based on actual project conventions):

```python
ada_attention(q, k, v, *, valid, positions, doc_ids, config, compressor,
              alpha=None, far_bias=None, backend="reference") -> Tensor
# q,k,v [B,H,N,D] projected but unrotated. Returns [B,H,N,D].
```

An `nn.Module` owns QKV, output projection, learned split directions and calibration parameters, while the stateless attention core is separately testable. Avoid relying on Hugging Face internals. Ensure the dense reference and compiled function receive identical inputs/config and parameter values. Require `is_causal=False` equivalent behavior; do not accept or silently apply a causal mask.

Use `git init`, create a clean baseline commit, and make milestone commits. Do not push credentials, datasets, private data, large models, or raw experiment artifacts. No new remote repository creation/push without owner's authorization. Keep the package and working title separate from the Bangla model name.

## 4. GPU implementation strategy

### A. Dense reference (mandatory first)

Use PyTorch FP32/FP64 tensor ops and explicit scores/masks for tiny inputs. Correctly mask padding, inactive slots, local compressed summaries, nonlocal raw entries and cross-document pairs. Concatenate raw and representative K/V, calculate score formula, softmax and output. Safe fallbacks for empty rows. This expensive path is an oracle only, never the target training kernel.

### B. Compiled FlexAttention backend

Use the installed PyTorch/CUDA/Triton stack that actually supports the RTX 5070 Ti (compute capability detected at runtime). Record exact versions and `torch.cuda.get_device_properties`. Start with fixed sequence buckets and head dimension 64, BF16, then test more cases.

1. Compile/fuse the pooling function where possible (tensor reshape, broadcasting, masked reduction, sigmoid, batched dot products), avoid `.item()`, data-dependent shape changes or loops over individual queries.
2. Assemble raw K/V followed by slot K/V. `kv_len=N+ceil(N/L)*S`. Use `create_block_mask` with `mask_mod` implementing the precise visibility rules. Store masks/caches for static layouts keyed by shape/config/device. Rebuild when document layout changes; include cost in end-to-end speed. Do not cache a mask across distinct document layouts.
3. `score_mod` uses safe indexing into precomputed log-mass, C_LOCAL/C_FAR and learned alpha/bias tensors. It applies only scalar arithmetic/indexing and optional distance-table lookup. Avoid indexing summary arrays with raw-token indices in a `where` branch; clamp or use padded lookup tables so both branches are safe. Use FP32 for count/log calculations. Do not detach trainable masses or bias just to get compilation working.
4. Use `torch.compile` on attention/module; begin with `dynamic=False` and `fullgraph=True` diagnostics on the intended static shape. Check graph breaks, backend selected, recompilations, and gradient correctness. Consider `max-autotune` only after functional correctness. Avoid tuning on every sequence length.
5. FlexAttention's existing Triton backend supports captured trainable buffers; verify this with the actual installed version. FlashAttention-4 support for these gradients is a known limitation in the documented implementation; do not assume it works merely because the card is Blackwell. Prefer verified Triton path for the trainable score modification. If the framework changes, recheck docs and backend capabilities.
6. Compare physical GPU tile sizes/alignment (e.g. mask block size 64/128 separately from logical L). Avoid claiming sparsity based only on logical token counts: the GPU can compute partially masked tiles. At N=1024, the summary tail may occupy a single padded tile. Tune after correctness; keep changes versioned.

If FlexAttention cannot differentiate captured scores or is slower than expected, do not give up or silently train the dense oracle. Diagnose versions/layouts. Fallback experiment: separate exact local SDPA/Flex and compressed far attention, return logsumexp of each branch, combine with `softmax([LSE_local,LSE_far])` weighted branch outputs (including calibrated offsets in branch log-normalizers). This is mathematically identical to a unified softmax when scopes are disjoint and use matching scores; handle empty branches. It still uses two kernels and needs benchmarking. Do not substitute a fixed output gate (different mathematics).

### C. Custom Triton only if profiled need

First optimize/fuse compressor if it dominates: combine block sums/masses/weighted K/V reductions, avoiding redundant global memory writes. Preserve tested reference and correct backward; custom operators must register autograd/fake/meta support as needed for `torch.compile`, with numerical and gradient equivalence. Whole attention kernel development is out of scope until ordinary FlexAttention performance has been measured. No premature handwritten CUDA kernels.

## 5. Mandatory correctness tests (pytest)

Build unit tests before any pretraining. Every test must record assumptions (dtype, epsilon, positions, padding). Test CPU reference even without CUDA. GPU tests should skip clearly when unsupported and must be run on the actual GPU before asserting compile compatibility.

| Test | Expected result |
|---|---|
| Shapes/dtypes | Output `[B,H,N,D]`; same intended dtype; no unwanted casts or materialized N² training buffers. |
| Mass conservation | Sum over two representative masses equals valid original token count. |
| First moments | Weighted summary K/V sums reconstruct original block K/V sums. |
| Bounds (`soft2`) | Representative vectors are within per-coordinate minima/maxima up to tolerance; masses positive for nonempty blocks. |
| Homogeneous block | Full vs compressed attention agree with multiplicity correction, positional bias/RoPE disabled and alpha=0. |
| Distinct populations | Original unclamped quadrature FP64 recovers 31 zero key/value entries and one key=6,value=1 for scalar q=1: exp(6)/(31+exp(6))≈0.92864. Stable soft pooling is evaluated for error, not required to be exact. |
| Degenerate/empty block | No NaN/inf, no empty-slot contributions, valid gradients. |
| Equal logits | 64 local and 960 far original tokens: alpha=0 gives local mass 6.25%; alpha=1 gives 50% (both nonempty, zero region bias). |
| Mass splitting | Splitting an identical representative into two identical representatives of total same mass does not change output, since region count stays fixed. |
| Local-only | When no far blocks exist, ADA equals standard attention over visible local raw tokens. |
| Bidirectionality | Perturb an allowed future V/K and confirm output at earlier query changes. Also test earlier-to-later. |
| Visibility | All near raw keys visible, far raw excluded, near summaries excluded, far summaries visible, no double count. |
| Padding | 1, nonmultiple-of-L, full, partial and all-padding test rows. All-invalid query outputs zero. |
| Document isolation | Changing document B cannot change any token output of document A; also verify gradients do not cross. |
| Positional metadata | Centers correct for partial blocks; no cross-doc rotation; position IDs reset. |
| Dense oracle vs Flex | Forward outputs within justified tolerance; compare gradients for Q, K, V, u, tau, alpha, far bias and projection weights. |
| Gradcheck | FP64 reference with small distinct nondegenerate inputs; avoid nondifferentiable clamp boundaries. |
| BF16 stability | No NaNs under zero variance, large logits, random inputs, mixed padding; compare against FP32. |
| Compile/full graph | Forward, backward, optimizer step; no unexpected graph breaks or repeated compilation over 20 same-shape iterations. |
| Checkpoint/reload | Same output after save/load, RNG states captured for training resume. |

Suggested tolerance: FP64 analytical tests ~1e-8 (or better where exact), FP32 ~1e-5 to 1e-4, BF16 use relative L2 and max absolute error with scale-aware thresholds; record actual errors rather than silently loosening tolerances. Compare normalized gradient error as well; BF16 numerical error is expected, biased/absent gradients are not. Test across seeds and edge shapes.

Initial CLI target: `pytest -q -m 'not cuda'`; GPU: `pytest -q -m cuda` (configure markers). Record logs and environment. No requirement of a CUDA device in CI for CPU tests.

## 6. Evidence before pretraining — staged go/no-go gates

### Gate 0: environment and correctness

Print environment, verify BF16 CUDA matmul and backward, confirm actual device availability. Run all reference tests, then GPU parity & compile tests. Stop and diagnose on any failed correctness test. No claim that ADA is torch-compileable until real forward/backward pass works.

### Gate 1: microbenchmarks on 5070 Ti

Use same shape, dtype, model dimensions and inputs for all variants. Benchmark at N=512,1024,2048,4096 (8192 optional, only if feasible), batch sizes 1,2,4 where fit, H=6 or 12, D=64. Include full MHA optimized SDPA/Flash, SWA with efficient backend, one-slot pooled, soft2 with/without calibration, optional quadrature2. Also benchmark mixed schedules as full transformer blocks/model stack, not merely isolated attention scores.

- Warm up compile/autotune separately; record compile seconds and steady-state performance. Use CUDA events and synchronization, warm-up >=10 and timed >=30 iterations (adjust based on variance), report median/p90 and repeat independent timed runs. Time forward, forward+backward, and full training step separately. Clear peak-memory stats before measured run; record allocated and reserved peak VRAM. Include QKV projections, compressor, masks, output projection, FFN and objective for full-step numbers. Report preprocessing time, actual kernel backend and fallback status, tensor shapes, padding ratio, precision, GPU power/clock if recorded. Include effective valid tokens/sec, not padded tokens/sec. Distinguish compilation time from persistent runtime and cold start.
- Track OOM rather than deleting difficult cases. Compare on common fitting shapes, then separately max-fit batch/context throughput.
- Compare at W=192 exact block-aligned coverage as well as user's production SWA=512; a narrow ADA window vs wider SWA is a legitimate design trade-off, NOT an isolated compression improvement. Compare block-aligned SWA to isolate compression. Use 512 local `hybrid` baseline in final practical comparison; tune W only on validation if necessary.
- To avoid wasting time, default gate: if ADA is consistently >20% slower end-to-end at 1024 and 2048 and has no promising quality/long-context advantage, optimize once or shelve; do not train big. If >=5–10% faster with acceptable error at useful longer contexts, or comparable runtime with a credible quality hypothesis, advance. These are engineering screening criteria, not statistical claims or guaranteed performance.

### Gate 2: numerical approximation and targeted tasks

No full pretraining required for this stage.

1. Run random Q/K/V cases: homogeneous, two populations, many populations, varying key directions, one rare outlier, conflicting values and randomized positions. Compare full attention and local-only, one-slot with mass correction, two-slot `soft2`, quadrature2, and calibration variants. For approximation error tests set calibration OFF first; its purpose is changing the distribution, not mimicking full attention. Compare relative L2 of output, cosine similarity, and far-attention mass error. Record mean/median/quantiles and worst cases.
2. Extract Q/K/V from an accessible pretrained full-attention encoder using real held-out Bangla and small generic-language samples. Use matched positions/metadata and layers. Probe both 512–1024 and longer contexts only where pretrained model supports them. For a fair diagnostic use identical Q/K/V, fit any learned split direction only on separate calibration data, never on eval. Frozen-model approximation is only an inexpensive diagnostic, not proof of behavior after native pretraining; report that limitation.
3. Implement synthetic bidirectional associative recall (key-value pairs + distractors, query must identify value from left or right). Train a tiny encoder for this task or fixed readout; vary distance, context length, distractor count, minority key frequency and padding. Measure accuracy by left/right distance and across random seeds. Ensure no shortcut through labels, token position or data generation. Use unseen held-out combinations. Add optional span/negation-style task if easy, not mandatory.
4. Report mean slot separation, soft assignment mass distribution, far/local attention mass, per-head alpha/far bias ranges and quadrature clipping frequency. Check if the second slot collapses or far attention is ignored. Gate: prefer soft2 only if it consistently beats mean1 on meaningful failure cases or optimizes a measurable practical bottleneck. If no benefit from compression beyond mean1, re-evaluate the novelty hypothesis before training. Don't force calibration to win at approximating full attention.

### Gate 3: tightly budgeted small encoder pilot

A pilot is a screening experiment, not final evidence. Reuse your existing trainer if possible; do not build a full competing trainer from scratch. Start with 8 layers, d_model=384, 6 heads, d_head=64, FFN=1024 SwiGLU, 48K vocab: roughly 32.6M discriminator parameters before generator/heads. Same parameter budget (report extra parameters), pre-norm, optimizer, LR schedule, tokenizer, data splits and random seed across variants. Identical sequence buckets, batch valid-token budget, and training exposure; measure actual compute/time. If pilot needs lower memory, reduce microbatch with gradient accumulation. Do not change architecture/objective mid-comparison.

**Minimal first-round matrix** (only after gates 0–2):

| ID | Attention | Question |
|---|---|---|
| P0 | Full MHA | Dense quality/time reference. |
| P1 | MHA+SWA | Main modern baseline. |
| P2 | Block-local + mean1 pooled far with log-mass; no region calibration | Strong mechanism-matched prior-art-inspired control. |
| P3 | Pure ADA soft2 + log-mass; calibration OFF | Does multi-slot compression itself help? |
| P4 | Pure ADA soft2 + calibration ON | Does adaptive calibration contribute? |

P2 uses one slot while P3 uses two; to isolate quality beyond slot count, add a **matched-capacity P2b** only if P3 beats P2: two standard learned pooling slots using independent/normalized assignment logits, same mass correction, no regional calibration. Use equal slot count (and report parameters) and identify if P2b is simply equivalent to soft2 under two complementary logits; if mathematically equivalent, document equivalence, do NOT present them as independent competing mechanisms. In that event use a distinct equal-slot control (e.g. split far blocks into two contiguous half-block means) and evaluate quadrature2 if its novelty is of interest. The representative construction alone is not novel if it is just equivalent to conventional learned pooling.

LongT5-inspired control is not a claim of faithfully reproducing the published model. If feasible, add an exact implementation of TGlobal-style block-sum + LayerNorm, local plus global attention from the paper, in our shared backbone at pilot scale. Label differences (LongT5 also sees local-block summaries). Likewise consider Poolingformer/FMA/MuSe if a suitable, licensed, efficient, bidirectional reference exists. Prior work need not be retrained at full scale. Do NOT use cherry-picked published scores as a controlled comparison. If a direct FMA/MuSe head-to-head is impossible, explicitly limit claims to reproducible comparators and discuss related work.

Sequential adaptive budget (default, tune by measured throughput, explicit user approval for long runs):

- Run P0–P4 on identical first 20–30M processed tokens with one seed for screening, total 100–150M. Save curves, not just last checkpoints.
- If signal noisy, extend P1, P2 and P4 to 100–200M tokens each, resume with identical original schedules (set common maximum LR horizon up front; no restart/scheduler confound). Keep P3 extended if making calibration claim; do not compare different exposure. If P4 fails, stop or test P5 rare-MHA+ADA only if compression-related failures appear in diagnostics. A pilot with one seed is not enough for publication claims.
- Repeat critical comparisons P1/P2/P4 (and P3 if calibration claim) with 2–3 additional seeds at a defensible pilot budget; report mean/SD or paired bootstrap by evaluation items as appropriate. Use confidence intervals and note training-seed uncertainty separately. Evaluate fixed checkpoints and fixed early stopping protocol. Never select best test score after repeatedly tuning on test set.
- Optional language-transfer pilot on small generic-language data with shared architecture, budget and per-language tokenizer held fixed within each comparison; demonstrate portability, not cross-language SOTA. Do this only after core signal is established.

**Objective:** Plain ELECTRA RTD is the initial recommendation because it isolates architecture from a novel objective. If using generator, same generator architecture/training budget and sampling settings across variants; alternatively use a common frozen generator with the same corruption stream for a controlled pilot, clearly distinguish it from vanilla joint ELECTRA. Count all generator cost. If the existing trainer is not ready, use a shared MLM smoke test for infrastructure, but do NOT use MLM vs RTD runs to attribute differences to attention. Keep objective constant for main model comparison.

ModernELECTRA's boundary-window reconstruction is an optional independent experiment, not part of ADA. With 48K vocab, all-token reconstruction can be expensive despite small head; chunk/fuse cross entropy and monitor objective cost. Compare RTD vs RTD+reconstruction on matched attention configuration and exposure before choosing. Changing reconstruction sampling fraction changes the objective; document it as a variant. Use identical objective for both main architectures, including generator, auxiliary loss weight, curriculum, and sample count. Do not launch a full factorial matrix at full scale.

### Gate 4: main pretraining — separate integration phase

Only after user reviews results: port the validated attention package into the main Bangla encoder (pinned Git commit or editable installation); same two model configs except attention. Train baseline MHA+SWA and best validated ADA variant, preferably pure ADA. Sparse MHA+ADA may win if pure fails; report that honestly. Use sub-250M discriminator (e.g. 24 layers, 768 hidden, 12 heads, D64, FFN=2048 SwiGLU, 48K vocab ≈207M, excluding generator and heads) only after measuring memory and speed. Consider smaller size if throughput budget is impractical. Keep context and data schedule matched; do not assume 10B unique tokens equals 10B total exposure. Account for corpus quality, deduplication, contamination checks, licensing, eval split, tokenizer fertility, generator cost. Start with short context training and evaluate longer context extension separately if chosen. No full pretraining without owner approval.

Budget formula: training hours = processed valid tokens / measured end-to-end tokens/sec / 3600. At 5K tok/s a single 10B-token pass takes ~23.1 days, before overhead. Pilot 125M total takes ~6.9 hours at same throughput; actual pilot speed may differ. Measure; don't forecast based on bare attention kernel. Use local time budgets and checkpointing/resumption.

## 7. Research evaluation and reporting

Primary paper hypothesis: ADA improves quality vs compute/time at matched model size/data/objective. Do not equate fewer score evaluations with speedup; do not claim pure ADA beats MHA/SWA unless measured. For sparse ADA hybrid calculate the cost of all dense layers. Report data tokens, steps, parameters, wall time, valid throughput, peak VRAM, estimated FLOPs (method clearly defined), context length, training objective, hardware/software, and test results with uncertainty.

### Metrics and questions

| Claim | Minimum evidence |
|---|---|
| Better distant information retention | Synthetic recall by distance/direction + real long-span QA/retrieval where available; compare P2/P3/P4; approximation diagnostics. |
| Multi-representative benefit | Mean1, equal-slot simple control, proposed compressor; same regional correction and budget. |
| Regional calibration benefit | P3 vs P4, identical compressor, with mass correction in both. Inspect calibration statistics. |
| Replaces MHA+SWA | P1 vs pure ADA at same data, context, objective, budget and hardware; optional rare global-layer ablation. |
| Hardware-friendly | Compiled fwd/bwd/optimizer runs, steady throughput, peak VRAM vs strong optimized baseline, shape-dependent performance. |
| General encoder quality | Same fine-tuning and evaluation for all trained encoders; not only RTD loss. |
| Language agnostic | No language-specific logic, generic synthetic task and preferably controlled secondary-language pilot. |

Main Bangla tasks: use official BanglaBERT/BangLUE splits and protocol where possible (sentiment macro F1, NLI accuracy, NER micro F1, QA EM/F1). Include BanglaBERT base 110M/large 335M and newer relevant released models (e.g. BnLM if available) in downstream external benchmark comparison. Verify current leaderboard, dataset availability and evaluation licenses before final claims; compare actual own checkpoints when possible. Add one long-context task with real meaningful dependencies; if limited to 1K, do not claim 8K language understanding solely from synthetic or kernel tests. If claiming improved embedding quality from ModernELECTRA, evaluate semantic similarity/retrieval; RTD loss is not comparable evidence of embedding quality. Report per-task metrics and aggregate definition.

Fine-tune on identical splits, preprocessing, optimizer search space and budget; evaluate multiple seeds for key comparisons. Predeclare primary metric, practical margin, validation strategy, train/eval token budget and test timing. Report failure cases and null results; no unearned SOTA claim. A journal contribution can be strong if the novel technique improves a meaningful efficiency/quality operating point with convincing controls, even if not best on every task. Reproducing all prior works is not required, but the closest applicable ones must be addressed fairly.

### Run manifest + results format

Each run must have run_id, git_commit, architecture, attention schedule, compressor, calibration flag, block size/radius/slots, seed, tokenizer hash, data split/hash, generator/objective, model parameter count, actual config, GPU/CUDA/PyTorch/Triton versions, backend, precision, sequence buckets, valid tokens processed, step count, compile time, wall time, throughput, allocated/reserved VRAM, checkpoint path, errors, and metrics. Save JSONL or CSV + readable Markdown report. Checkpoint seeds, optimizer, scheduler, scaler if applicable and data cursor. Store small reports in Git, raw large runs elsewhere. Do not commit 10B corpus/checkpoints.

## 8. Related work to inspect before writing novelty claims

1. Poolingformer, ICML 2021: https://arxiv.org/abs/2105.04371 — local and pooled context, not new by itself.
2. LongT5, Findings NAACL 2022: https://aclanthology.org/2022.findings-naacl.55/ — transient global fixed-block aggregation; closest simple encoder mechanism. Read §3.1.2.
3. Token Merging, ICLR 2023: https://arxiv.org/abs/2210.09461 — proportional log-size attention; mass correction is prior art.
4. Native Sparse Attention, 2025: https://arxiv.org/abs/2502.11089 — compressed, selected and local attention with learned gates; compare principle, not necessarily reproduce decoder kernel.
5. Multipole Semantic Attention, 2025: https://arxiv.org/abs/2509.10406 — clustered distributions and covariance corrections; relevant both causal and acausal approximation. Do not claim distribution statistical approximation is new.
6. Fast Multipole Attention, 2023 preprint / 2026 Neural Networks article: https://arxiv.org/abs/2310.11960 ; https://doi.org/10.1016/j.neunet.2026.109847 — learned hierarchical multiresolution near/far attention, including bidirectional modeling.
7. The Gating Mechanism of KV Cache Eviction, Nov 2026 preprint: https://arxiv.org/abs/2611.07605 — centroid K/V + log cluster-size inside same softmax, inference-focused. Closely overlaps shared softmax and multiplicity.
8. ModernBERT: https://arxiv.org/abs/2412.13663 — optimized encoder with alternating attention; core practical baseline.
9. DeBERTa: https://arxiv.org/abs/2006.03654 — explicit content/position score interactions; complementary problem, not claimed replicated by ADA.
10. ELECTRA: https://arxiv.org/abs/2003.10555 — sample-efficient pretraining.
11. ModernELECTRA preprint: https://arxiv.org/abs/2611.31495 — optional objective; verify version and claims.
12. BanglaBERT: https://aclanthology.org/2022.findings-naacl.98/ — main language benchmark reference.
13. BnLM, IEEE Access 2026: https://doi.org/10.1109/ACCESS.2026.3701520 — newer competitor to verify.
14. FlexAttention docs: https://docs.pytorch.org/docs/stable/nn.attention.flex_attention.html ; https://pytorch.org/blog/flexattention/ ; https://pytorch.org/blog/flexattention-for-inference/ ; https://pytorch.org/blog/flexattention-flashattention-4-fast-and-flexible/ — verify installed backend and trainable bias support; performance reported on datacenter GPUs is not a guarantee for 5070 Ti.

Before freezing claims, inspect full papers/code of closest comparators and search variants of: "local compressed attention", "multiple representatives block attention", "soft clustering key-value attention", "proportional attention", "cardinality correction", "query-dependent regional normalization", "hierarchical attention", and "adaptive span". Maintain claim-to-source table, include negative search results cautiously, do not claim first-ever from a limited search. A name collision alone does not settle novelty. If close match found, identify exact differences and adjust contribution framing.

## 9. First session checklist and stop conditions

- [ ] Repository initialized, README and plan copied, environment check written.
- [ ] Config and dense reference, mean1 and soft2 implemented.
- [ ] Mathematical identities, padding/masking, bidirectionality, gradients verified.
- [ ] Original unclamped quadrature reference and toy test; bounded candidate separately documented.
- [ ] Optimized MHA/SWA comparators, FlexAttention implementation.
- [ ] GPU parity and compile test, recorded software/hardware.
- [ ] Reproducible GPU benchmarks and numerical approximation summary.
- [ ] Review whether method is worth pilot; stop before long jobs.
- [ ] Small training screen only when authorized and evidence supports it.
- [ ] Main model integration only after Farhan reviews pilot results.

Stop at first failing gate; diagnose and fix. If it cannot be fixed efficiently, produce a short report explaining what failed and concrete options. Do not keep adding mechanisms, layers, hyperparameters or new training objectives to rescue negative results without recording and obtaining approval for scope expansion. If ADA does not beat simple pooling or the practical hybrid at a useful operating point, narrow claims, revise or shelve it. Negative results are useful; weeks of uncontrolled pretraining are not.

## 10. Copy-paste starting prompt for Codex

> Read `docs/IMPLEMENTATION_PLAN.md` completely. Work in a new local `ada-attention` Git repository, not my Bangla encoder repo. Implement milestone 1 only: environment check, project skeleton, ADA dense reference with the specified soft2 compressor, mean pooling control, original quadrature reference, masks and regional calibration, plus the required CPU unit and gradient tests. Use Python/PyTorch and a clean modular API. Run the tests and fix failures; report exact passed/skipped/failed counts, equations and assumptions, and make a local Git commit. After reference correctness, implement the CUDA/FlexAttention backend and run the GPU correctness/compile tests and short microbenchmarks only if CUDA is available. Do not claim compile compatibility if GPU tests were skipped; do not install or upgrade GPU packages destructively without asking. Do not launch pretraining or push anything remotely. Provide a concise milestone report, benchmark JSON and recommended go/no-go decision. Do not invent results. If the machine lacks a GPU, continue CPU work and supply reproducible commands to run on my RTX 5070 Ti.

**End of handoff.**
