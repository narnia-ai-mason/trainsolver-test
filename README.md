# Transolver-3

A PyTorch implementation of [Transolver-3: Scaling Up Transformer Solvers to
Industrial-Scale Geometries](https://arxiv.org/abs/2602.04940), tuned to run on
consumer GPUs (24 GiB) as well as data-center cards.

The model is a Physics-Attention transformer that learns a continuous
geometry → field mapping. It scales to industrial-scale meshes via three
architectural levers from the paper:

- **Faster slice & deslice** (§3.2). Linear1 (value projection) and Linear3
  (output projection) are applied in slice space, so the `(B, H, N, D)`
  intermediates are never materialized.
- **Geometry slice tiling** (§3.2). The N mesh points are processed in tiles
  and the slice-weight aggregation `Σ_n x ⊗ w` is accumulated under gradient
  checkpointing, so the `(B, H, N, M)` slice-weight tensor is never fully
  materialized either.
- **Physical-state caching at inference** (§3.3). Each layer's post-attention
  slice tokens (`proj_s`, shape `(B, H, M, C)`) are cached once and reused to
  decode arbitrary mesh queries chunk-by-chunk, with the residual stream
  offloaded to host RAM between layers.

## Quickstart

```bash
# Train on dataset/vtk/*.vtk surface meshes (DrivAerNet++-style)
uv run main.py train --auto-idle --devices 4

# Predict per-point pressure on STL inputs, save .vtp for ParaView
uv run main.py infer --ckpt transolver3.ckpt --stl dataset/stl/
```

## VRAM presets

The paper's recipe (Table 6) targets A100 80 GiB. The 24 GiB rows below are
**measured** on RTX 4090 with `--devices 4 --batch-size 1 --precision bf16-mixed`
via `scripts/run_profiles.py`. The 40 GiB and 80 GiB rows are extrapolated
projections.

| GPU class                       | `--n-subsample` | `--n-layers` | `--tile-size` | `expandable_segments` | Status     | Peak VRAM (per rank) | Notes                                                                      |
|---------------------------------|-----------------|--------------|---------------|-----------------------|------------|----------------------|----------------------------------------------------------------------------|
| 24 GiB conservative             | 100 000         | 24           | 65 536        | —                     | ✅ measured | ~14.1 GB             | Fastest (49 s/epoch×4); use when host-side I/O matters more than coverage  |
| **24 GiB recommended**          | 150 000         | 24           | 65 536        | **required**          | ✅ measured | ~20.5 GB             | Paper depth, 50% larger N than the conservative row; needs the env var      |
| 24 GiB shallower alt.           | 200 000         | 16           | 65 536        | —                     | ✅ measured | ~18.4 GB             | AhmedML depth (paper Table 6), larger subsample; for `L=24` see above       |
| ~~24 GiB, L=24 + N=200k~~       | 200 000         | 24           | any           | tried both            | ❌ OOM      | 22.1–23.4 GB         | Doesn't fit on 24 GiB even with `expandable_segments` (-750 MB only)       |
| 40–48 GiB (A100 40, A6000 48)   | 300 000         | 24           | 100 000       | —                     | projected  | —                    | Paper-recommended tile size                                                |
| 80 GiB (A100, H100) — DrivAerML | 400 000         | 24           | 100 000       | —                     | projected  | —                    | Paper recipe                                                                |
| 80 GiB — AhmedML                | 400 000         | 16           | 100 000       | —                     | projected  | —                    | Paper recipe                                                                |

Other knobs are kept at the paper's values across all presets:
`--hidden-dim 256 --slice-num 64 --heads 8 --dim-head 32 --mlp-ratio 2
--precision bf16-mixed`.

The recommended row needs the env var prepended:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  uv run main.py train --auto-idle --devices 4 \
    --n-layers 24 --n-subsample 150000 --tile-size 65536
```

### Notes from the 24 GiB sweep

- **`expandable_segments:True` flips L=24 + N=150k from OOM to passing.**
  Default allocator: peak 20541 MB before OOM in epoch 2.
  Expandable: peak 20539 MB and finishes 4/4 epochs cleanly. **Same memory,
  zero fragmentation overhead** — the OOM diagnostic's "reserved but
  unallocated" 2 GB exactly accounted for the gap. This is the canonical case
  for the env var.
- **It does NOT, however, save absolute-capacity OOMs.** L=24 + N=200k peaks
  at 22074 MB with `expandable_segments` vs. 22828 MB without — about 750 MB
  back, still above the 24 GiB ceiling once the validation-pass spike hits.
  The env var is for fragmentation, not magic.
- **`n_subsample` is the dominant memory dial.** L=24 + N=100k uses 14.1 GB,
  N=150k uses 20.5 GB, N=200k OOMs. The bend is sharp; sweep cautiously when
  pushing toward 24 GiB.
- **`tile_size` is not a memory dial in this implementation.** Counter-intuitive
  but measured: with `L=24, N=200k`, peak was 23.4 GB at `tile=16k`,
  22.8 GB at `tile=65k`, and 20.6 GB at `tile=131k` — *larger* tiles used
  *less* memory. The deslice phase's `torch.cat` over many small chunks
  fragments the caching allocator. Stick with the default unless profiling
  shows benefit.
- **Validation is where the peak lives.** Sysstat traces show training
  oscillating around 21–22 GB, then a brief 23.8 GB spike at epoch boundaries
  — that's the validation forward over the full ~450k-point mesh (no
  subsampling). A config that fits the training step but not the spike OOMs
  at end of epoch 1, not at start.
- **Analytic memory estimates underpredict by 5–7×.** The bf16-mixed master
  copy + grads + AdamW state, DDP all-reduce buffers, cuDNN workspaces, and
  caching-allocator reservations are not in the residual-stream + tile-transient
  formula. Trust measurements over arithmetic.

## Training schedule

Defaults follow Table 6 of the paper:

| Knob                 | Default                                   | CLI flag                |
|----------------------|-------------------------------------------|-------------------------|
| Optimizer            | AdamW, `weight_decay=0.05`                | `--weight-decay`        |
| LR schedule          | linear warmup (5%) → cosine to `1e-6`     | `--warmup-fraction`, `--min-lr` |
| Peak LR              | `1e-3`                                    | `--lr`                  |
| Epochs               | 500                                       | `--epochs`              |
| Batch size           | 1 (per GPU; supports `--grad-accum`)      | `--batch-size`          |
| Gradient clip        | 1.0                                       | `--max-grad-norm`       |
| Precision            | `bf16-mixed`                              | `--precision`           |

## Inference modes

The `infer` subcommand has two paths:

- **Default**: a single forward over every mesh point. Geometry slice tiling
  still bounds memory inside each Physics-Attention block, but the residual
  stream `(N, C)` stays on the GPU across blocks. Good up to ~10⁵–10⁶ points.
- **`--use-cache`**: streams chunks through `encode_states` +
  `decode_with_cache` (Section 3.3). The residual stream lives on the CPU
  between layers; only one chunk of size `--chunk-size` (defaults to
  `tile_size`) is on the GPU at a time, so peak VRAM is bounded by
  `chunk_size · C` regardless of `N`. Required for full-mesh inference on
  consumer cards.

Host-RAM cost for `--use-cache` is about `N · C · 2 bytes` for the residual
stream (≈ 4 GB for an 8M-point surface mesh at `C=256`, bf16).

```bash
# Cached path, chunk explicitly (override default tile_size)
uv run main.py infer --ckpt transolver3.ckpt --stl dataset/stl/ \
    --use-cache --chunk-size 65536
```

### Measured inference VRAM/wall (208k-point STL, RTX 4090, L=16 ckpt)

| mode      | `--chunk-size` | peak VRAM | wall (s) |
|-----------|----------------|-----------|----------|
| forward   | —              | 1468 MB   | 0.90     |
| `--use-cache` | 16 384     | **210 MB** | 1.52    |
| `--use-cache` | 32 768     | 347 MB    | 1.65     |
| `--use-cache` | 65 536     | 635 MB    | 1.69     |
| `--use-cache` | 131 072    | 1275 MB   | 1.71     |
| `--use-cache` | 262 144    | 2089 MB   | 1.69     |

Cache-mode VRAM is **almost exactly linear** in `chunk_size` (≈ 9.96× from
16 384 → 262 144 vs. the 16× ratio); the small offset is fixed per-layer
overhead. Wall time is roughly flat across `chunk_size` within cache mode —
total work is the same, just sliced differently. **`cache @ 16 384` gives a
~7× VRAM reduction over forward at a ~1.7× slowdown** — the right operating
point when the full residual stream wouldn't fit.

## Profiling

`scripts/run_profiles.py` runs the full training × inference matrix as
isolated subprocesses so a per-cell crash (OOM, etc.) never aborts the whole
sweep. Append-mode by default: cells with an existing successful artifact are
skipped on rerun, so adding a new entry to `TRAIN_MATRIX` only runs that cell.

```bash
uv run python scripts/run_profiles.py            # append; runs only new/failed cells
uv run python scripts/run_profiles.py --force    # redo everything from scratch
```

Artifacts land under `out/profile/`:

```
out/profile/
├── ckpt/<run>.ckpt
├── train/<run>/{stdout.log, sysstat.csv, rank0.<…>.pt.trace.json, rank{N}_summary.json}
├── infer/<run>/{results.csv, vtp/}
└── report.md                # aggregated markdown summary (read this)
```

The torch.profiler trace files open in `chrome://tracing` or
`tensorboard --logdir out/profile/train/<run>`.

## Departures from the paper

- Defaults aim at a 24 GiB budget rather than A100 80 GiB. Bump
  `--n-subsample`, `--n-layers`, and `--tile-size` per the preset table for
  paper-faithful runs.
- Linear1 bias is added **after** dividing by the slice mass `d`, so the
  optimization equals the original Transolver's semantics
  `(W · s_raw) / d + b` rather than `(W · s_raw + b) / d`.
- `encode_states` / `decode_with_cache` chunk **across** layers (CPU offload
  of the residual stream); the paper describes this in §3.3 but doesn't spell
  it out in pseudocode.
