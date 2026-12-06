# Adaptive Distribution Attention

ADA is a standalone PyTorch experiment for fully bidirectional encoder attention. Each token attends to exact nearby tokens and mass-weighted representatives of distant blocks in the same document. This package operates on tensors and has no tokenizer, corpus, model-family or language dependency.

## Run the validation

Use Python 3.11+ and a CUDA-enabled PyTorch 2.12.x environment. The validated host uses Python 3.12, PyTorch 2.12.0+cu130 and Triton 3.7. With the existing environment active, run from the repository root:

```bash
python -m pip install -e . --no-deps
python scripts/check_env.py
python -m pytest -q -m 'not cuda'
scripts/test_gpu.sh python
```

Pytest also works directly from a checkout. The GPU scripts use temporary compiler caches. The parity script writes its measured errors to `results/cuda_parity.json`. Run CUDA checks before collecting timings.

## Use the module

```python
import torch
from ada_attention import ADAConfig, Attention, prepare_layout
from ada_attention.flex import prepare_mask

config = ADAConfig()                         # L=64, radius=1, two representatives
x = torch.randn(1, 1024, 384, device="cuda")
pos = torch.arange(1024, device=x.device)[None]
valid = torch.ones_like(pos, dtype=torch.bool)
layout = prepare_layout(valid, pos, torch.zeros_like(pos), config)
prepare_mask(layout, "ada")
layer = Attention(384, 6, config, backend="flex").cuda()
run = torch.compile(layer, dynamic=False, fullgraph=True)
with torch.autocast("cuda", dtype=torch.bfloat16):
    y = run(x, layout)                       # [1, 1024, 384]
```

Prepare metadata once per batch and share the resulting read-only layout across layers. Rebuild it for changed padding or documents. Layout preparation performs validation outside the compiled forward. The API accepts nonmultiple lengths, pads internally, and returns the original length with exactly zero padded rows. Multiple documents in one row require block-aligned boundaries and caller-supplied document-relative position IDs.

For small oracle comparisons, use `backend="reference"` or call `ada_attention(q, k, v, *, valid=..., positions=..., doc_ids=..., config=..., compressor=..., alpha=..., far_bias=...)` with unrotated projected tensors. Alpha and far bias are per-query tensors of shape `[B,H,N]`. The dense oracle deliberately materializes scores. Use FP32/FP64 outside autocast for reference calculations. The accelerated module uses compiled FlexAttention/Triton, with Flash SDPA for unrestricted full attention. The backend and tile controls are documented in the [PyTorch 2.12 FlexAttention API](https://docs.pytorch.org/docs/2.12/nn.attention.flex_attention.html#flexkerneloptions).

## Mechanism and controls

- Each head projects unrotated keys onto a learned direction. Within each block, center and standardize those scalars with variance epsilon `1e-5`. For `soft2`, split each valid token between two slots with complementary sigmoid weights bounded away from zero by `1e-4`. Temperature starts at 1.5 and stays in (0.5, 4).
- The same assignments form both K and V centroids. Their sums are the slot masses. Reductions use FP32, or FP64 for the double-precision oracle. Empty slots have zero mass and are masked. `mean1` uses one centroid. Experimental `quadrature2` supports the original unclamped construction and an optional skew clamp in the dense oracle.
- Raw Q/K use token RoPE. Centroids use the same frequency basis at the midpoint between first and last valid positions (min/max for ordered positions). Queries see their own block and adjacent blocks within the radius, and only the summaries of more distant blocks. Default interior exact coverage is 192 tokens.
- A visible entry has score `q·k/√D + log(mass) − alpha·log(max(region_count,1)) + region_bias`. Counts refer to original valid tokens. A single softmax covers all visible entries. The compiled implementation subtracts the local offset from the whole row. Disabling calibration retains log mass. An optional signed summary-distance table clips relative block offsets at `distance_clip`.
- Full MHA, centered SWA and block-local controls share projections. For even SWA width 512, offsets run from −256 through +255. The practical hybrid uses SWA except for every third layer, counting from one. The optional ADA hybrid uses global attention at every eighth layer and the final layer.

## Reproduce measurements

```bash
scripts/bench_gpu.sh python --lengths 1024 2048 --output /tmp/ada-attention.jsonl
scripts/bench_gpu.sh python --scope stack --variants hybrid calibrated --lengths 1024 2048 --modes step step_rebuild --output /tmp/ada-stack.jsonl
PYTHONPATH=src python benchmarks/approximation.py --output /tmp/ada-approximation.json
```

Run the complete matrix and regenerate the result tables from the repository root:

```bash
scripts/sweep_gpu.sh python
python scripts/summarize_results.py --plot
```

The plot option uses matplotlib. The matrix covers seven variants per scope and twelve batch/length combinations. Re-running the sweep skips already successful matching cases.

The harness accepts `--lengths 512 1024 2048 4096`, `--batches 1 2 4`, `--heads 6` or `12`, `--tile 64` or `128`, and partial padding via `--padding`. Use the larger sweep as a separate GPU job. Results append to JSONL. Each round reports median/p90 CUDA-event latency, synchronized wall throughput of valid tokens and peak allocated/reserved bytes. `backward` includes forward and backward. `step` adds fused AdamW, and `step_rebuild` also rebuilds layout metadata and masks. Warm-up and first-call times are reported separately. Compiler caches can persist between processes.

The stack benchmark defaults to three pre-norm layers, six heads, width 384, and SwiGLU width 1024. Its synthetic per-token binary objective includes a readout and loss. It excludes token embeddings, corruption generation and data loading. Attention timings include QKV/output projections and use a linear readout for backward. The reference plan and measured findings are in [the implementation plan](docs/IMPLEMENTATION_PLAN.md) and [the milestone report](results/MILESTONE.md).

## Experimental score and pooling options

`ADAConfig(factorized_scores=True)` selects the alternative compiled ADA score path. After RoPE it appends three Q/K features for the log slot mass and both regional offsets. At D=64, the kernel uses 128 Q/K features, 64 value features and scale 1/8. The dense oracle continues to evaluate the additive formula. The optional signed distance table is supported on the original score path.

`ADAConfig(adaptive_threshold=True)` adds one parameter per soft2 head. Its effective threshold is `4*tanh(raw_threshold)` in projected-key units, applied after the optional standardization and before multiplication by temperature. Zero initialization reproduces the original split. The two flags can be enabled independently. When combining them, the native BF16 path missed the threshold-gradient check. Use `factorized_fp32=True` with factorization for the validated higher-precision core. The benchmark report quantifies its cost.

Measurements and reproduction commands for these options are in the [revised milestone report](results/revision/MILESTONE.md).

## Gate 2

The [Gate 2 milestone](results/gate2/MILESTONE.md) reports frozen multilingual-encoder approximation on document-disjoint Bangla and English samples, followed by a three-seed bidirectional recall screen. It includes the equal-budget contiguous-half control, layer/head measurements, paired comparisons, runtime, VRAM and reproduction commands.

### Seed-17 recall diagnosis

A frozen full-MHA solver recovered its pair-disjoint recall when the correct distant token remained exact. Factorized soft2 still struggled on new training-distribution episodes, and regional calibration reduced retrieval accuracy in this fit. The recommendation is to shelve the current pretraining proposal. [Diagnostic milestone and reproduction commands](results/diagnostics/MILESTONE.md) · [Correction to the Gate 2 fixed-halves comparison](results/gate2/ERRATUM.md)

## Static multi-resolution attention

Specify the total centered window independently of the compression block size. Mid uses the existing soft2 for two representatives or mean1 for one. Min uses exact SWA and Max exact bidirectional MHA. Both endpoints bypass the compressor. Packed documents follow the repository's block-aligned layout convention. Keep one spec per layer and build layouts outside the compiled forward pass.

```python
from ada_attention import LayerSpec, MultiResolutionAttention, layer_layout

spec = LayerSpec("mid", window=512, block_size=64, representatives=2, rope=True)
attention = MultiResolutionAttention(384, 6, spec, backend="flex").cuda()
layout = layer_layout(spec, valid, positions, doc_ids)
output = torch.compile(attention, fullgraph=True, dynamic=False)(hidden, layout)
```

[Hybrid A–E screening results and reproduction commands](results/hybrid_ada/MILESTONE.md)
