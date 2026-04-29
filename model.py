"""Transolver-3: Scaling Up Transformer Solvers to Industrial-Scale Geometries.

Implements the Physics-Attention block from Transolver-3 (arXiv:2602.04940) on
top of the original Transolver (ICML 2024) architecture, with the two key
optimizations:

1. Faster slice & deslice: by associativity of matmul, the value-projection
   `Linear1` and the output-projection `to_out` are applied AFTER aggregation
   into the M-slice latent space, instead of in the N-mesh space. This avoids
   materializing `(B, H, N, D)` projected tensors.
2. Geometry slice tiling: the N mesh points are processed in T tiles. Per tile
   we accumulate partial `wᵀ x` and `d = Σ_n w` under gradient checkpointing,
   so the `(B, H, N, M)` slice-weight matrix is never fully materialized.

A `train` entrypoint demonstrates multi-GPU training via Lightning Fabric.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Callable, Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


ACTIVATION = {
    "gelu": nn.GELU,
    "relu": nn.ReLU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
}


class MLP(nn.Module):
    def __init__(self, n_in: int, n_hidden: int, n_out: int, n_layers: int = 0, act: str = "gelu", res: bool = False):
        super().__init__()
        Act = ACTIVATION[act]
        self.pre = nn.Sequential(nn.Linear(n_in, n_hidden), Act())
        self.mid = nn.ModuleList(
            [nn.Sequential(nn.Linear(n_hidden, n_hidden), Act()) for _ in range(n_layers)]
        )
        self.post = nn.Linear(n_hidden, n_out)
        self.res = res

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)
        for m in self.mid:
            x = m(x) + x if self.res else m(x)
        return self.post(x)


class PhysicsAttention(nn.Module):
    """Transolver-3 Physics-Attention with faster slice/deslice + geometry tiling.

    Forward shape: (B, N, C) -> (B, N, C), where C == heads * dim_head.
    """

    def __init__(
        self,
        dim: int,
        heads: int = 8,
        dim_head: int = 64,
        slice_num: int = 64,
        dropout: float = 0.0,
        tile_size: int = 65536,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        inner_dim = heads * dim_head
        assert dim == inner_dim, "dim must equal heads * dim_head for the faster path"

        self.heads = heads
        self.dim_head = dim_head
        self.inner_dim = inner_dim
        self.slice_num = slice_num
        self.scale = dim_head ** -0.5
        self.tile_size = tile_size
        self.use_checkpoint = use_checkpoint

        # Slice-weight projection: per-token feature -> (heads, slice_num) logits.
        self.in_project_x = nn.Linear(dim, inner_dim)
        self.in_project_slice = nn.Linear(dim_head, slice_num)
        nn.init.orthogonal_(self.in_project_slice.weight)
        self.temperature = nn.Parameter(torch.full((1, heads, 1, 1), 0.5))

        # Linear1 (value projection), applied AFTER aggregation in latent space.
        # Weight reshape: (C, H, D); equivalent to original nn.Linear(dim, inner_dim).
        # Init must match the trunc_normal_(std=0.02) used for nn.Linear elsewhere
        # (Transolver original recipe). Raw nn.Parameter is NOT picked up by the
        # outer `_init_weights(.apply(...))` pass, so we initialize it explicitly.
        self.linear1_weight = nn.Parameter(torch.empty(dim, heads, dim_head))
        self.linear1_bias = nn.Parameter(torch.zeros(heads, dim_head))
        nn.init.trunc_normal_(self.linear1_weight, std=0.02)

        # Slice-token attention.
        self.to_q = nn.Linear(dim_head, dim_head, bias=False)
        self.to_k = nn.Linear(dim_head, dim_head, bias=False)
        self.to_v = nn.Linear(dim_head, dim_head, bias=False)
        self.attn_drop = nn.Dropout(dropout)

        # Output projection (Linear3), applied BEFORE broadcasting back to mesh.
        # Weight reshape: (H, D, C); equivalent to original nn.Linear(inner_dim, dim).
        # Same init story as `linear1_weight` above.
        self.to_out_weight = nn.Parameter(torch.empty(heads, dim_head, dim))
        self.to_out_bias = nn.Parameter(torch.zeros(dim))
        nn.init.trunc_normal_(self.to_out_weight, std=0.02)
        self.out_drop = nn.Dropout(dropout)

    # ---------- per-tile primitives ----------

    def _slice_weights(self, x_tile: torch.Tensor) -> torch.Tensor:
        """Compute slice weights for a tile: (B, Nt, C) -> (B, H, Nt, M)."""
        B, Nt, _ = x_tile.shape
        H, D = self.heads, self.dim_head
        x_proj = self.in_project_x(x_tile).reshape(B, Nt, H, D).permute(0, 2, 1, 3)
        logits = self.in_project_slice(x_proj) / self.temperature
        return F.softmax(logits, dim=-1)

    def _slice_partial(self, x_tile: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """One tile's contribution to (s_raw, d).

        Returns:
            s_partial: (B, H, M, C)  -- Σ_{n in tile} x_n ⊗ w_{h,n,:}
            d_partial: (B, H, M)     -- Σ_{n in tile} w_{h,n,:}
        """
        w = self._slice_weights(x_tile)
        s_partial = torch.einsum("bnc,bhng->bhgc", x_tile, w)
        d_partial = w.sum(dim=2)
        return s_partial, d_partial

    def _deslice_partial(self, x_tile: torch.Tensor, proj_s: torch.Tensor) -> torch.Tensor:
        """Broadcast slice-projected output back to a tile of mesh points.

        x_tile: (B, Nt, C) -- needed to recompute w via Linear2(x_tile)
        proj_s: (B, H, M, C)
        returns: (B, Nt, C)
        """
        w = self._slice_weights(x_tile)
        return torch.einsum("bhng,bhgc->bnc", w, proj_s)

    # ---------- forward ----------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        H, D, M = self.heads, self.dim_head, self.slice_num

        # ---- Slice phase: tile-iterated accumulation in latent space ----
        s_raw = x.new_zeros(B, H, M, C)
        d = x.new_zeros(B, H, M)
        for start in range(0, N, self.tile_size):
            end = min(start + self.tile_size, N)
            x_tile = x[:, start:end, :]
            if self.use_checkpoint and self.training:
                s_p, d_p = checkpoint(self._slice_partial, x_tile, use_reentrant=False)
            else:
                s_p, d_p = self._slice_partial(x_tile)
            s_raw = s_raw + s_p
            d = d + d_p

        # Linear1 in latent space: (B,H,M,C) -> (B,H,M,D). Bias is added AFTER
        # division by d so the result equals the original Σ_n w_n·(W x_n + b)/d
        # = (W·s_raw)/d + b — applying bias before the divide would scale it by
        # 1/d, which only matches the original at d == 1.
        slice_tok = torch.einsum("bhmc,chd->bhmd", s_raw, self.linear1_weight)
        slice_tok = slice_tok / (d.unsqueeze(-1) + 1e-5)
        slice_tok = slice_tok + self.linear1_bias[None, :, None, :]

        # ---- Attention among slice tokens (B, H, M, D) ----
        q = self.to_q(slice_tok)
        k = self.to_k(slice_tok)
        v = self.to_v(slice_tok)
        attn = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)
        s_attn = torch.matmul(attn, v)  # (B, H, M, D)

        # ---- Faster deslice: project before broadcasting ----
        proj_s = torch.einsum("bhmd,hdc->bhmc", s_attn, self.to_out_weight)  # (B,H,M,C)

        out_chunks = []
        for start in range(0, N, self.tile_size):
            end = min(start + self.tile_size, N)
            x_tile = x[:, start:end, :]
            if self.use_checkpoint and self.training:
                out_t = checkpoint(self._deslice_partial, x_tile, proj_s, use_reentrant=False)
            else:
                out_t = self._deslice_partial(x_tile, proj_s)
            out_chunks.append(out_t)
        out = torch.cat(out_chunks, dim=1) + self.to_out_bias
        return self.out_drop(out)


class TransolverBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        heads: int,
        dim_head: int,
        slice_num: int,
        mlp_ratio: int = 2,
        dropout: float = 0.0,
        act: str = "gelu",
        tile_size: int = 65536,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.attn = PhysicsAttention(
            dim=hidden_dim,
            heads=heads,
            dim_head=dim_head,
            slice_num=slice_num,
            dropout=dropout,
            tile_size=tile_size,
            use_checkpoint=use_checkpoint,
        )
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.mlp = MLP(hidden_dim, hidden_dim * mlp_ratio, hidden_dim, n_layers=0, act=act)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


@dataclass
class Transolver3Config:
    space_dim: int = 3       # coordinate dimension
    fun_dim: int = 0         # extra per-point input features (e.g. signed distance)
    out_dim: int = 1         # per-point output (e.g. surface pressure)
    hidden_dim: int = 256
    n_layers: int = 8
    heads: int = 8
    dim_head: int = 32       # heads * dim_head must equal hidden_dim
    slice_num: int = 64
    mlp_ratio: int = 2
    dropout: float = 0.0
    act: str = "gelu"
    tile_size: int = 65536
    use_checkpoint: bool = True


class Transolver3(nn.Module):
    """Transolver-3 model for industrial-scale geometries (e.g. DrivAerNet).

    Input:  (B, N, space_dim + fun_dim)  -- coordinates concatenated with features
    Output: (B, N, out_dim)
    """

    def __init__(self, cfg: Transolver3Config):
        super().__init__()
        assert cfg.heads * cfg.dim_head == cfg.hidden_dim
        self.cfg = cfg

        in_dim = cfg.space_dim + cfg.fun_dim
        self.embed = MLP(in_dim, cfg.hidden_dim * 2, cfg.hidden_dim, n_layers=0, act=cfg.act)
        self.placeholder = nn.Parameter(torch.rand(cfg.hidden_dim) / cfg.hidden_dim)

        self.blocks = nn.ModuleList(
            [
                TransolverBlock(
                    hidden_dim=cfg.hidden_dim,
                    heads=cfg.heads,
                    dim_head=cfg.dim_head,
                    slice_num=cfg.slice_num,
                    mlp_ratio=cfg.mlp_ratio,
                    dropout=cfg.dropout,
                    act=cfg.act,
                    tile_size=cfg.tile_size,
                    use_checkpoint=cfg.use_checkpoint,
                )
                for _ in range(cfg.n_layers)
            ]
        )
        self.head = nn.Sequential(nn.LayerNorm(cfg.hidden_dim), nn.Linear(cfg.hidden_dim, cfg.out_dim))
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, points: torch.Tensor, features: torch.Tensor | None = None) -> torch.Tensor:
        x = points if features is None else torch.cat([points, features], dim=-1)
        x = self.embed(x) + self.placeholder
        for blk in self.blocks:
            x = blk(x)
        return self.head(x)

    # ----- Inference with physical-state caching (Section 3.3 of the paper) -----

    @torch.no_grad()
    def encode_states(
        self,
        points: torch.Tensor,
        features: torch.Tensor | None = None,
        chunk_size: int | None = None,
    ) -> list[torch.Tensor]:
        """Build per-layer physical-state cache by streaming mesh chunks.

        The (B, N, C) residual stream is held on CPU between layers and only one
        chunk of size `chunk_size` lives on the GPU at a time, so peak GPU memory
        is bounded by `chunk_size · C` rather than `N · C`. This is what makes
        full-mesh encoding tractable on consumer-grade GPUs (24 GiB) for meshes
        whose residual stream alone would otherwise exceed VRAM.

        Per layer two streaming passes are made:
          - pass 1 accumulates `s_raw` and `d` to produce `proj_s` (the cache),
          - pass 2 applies deslice + MLP to update each chunk of the residual
            stream (written back to CPU).

        `chunk_size=None` falls back to the first block's `tile_size`.
        """
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        inp = points if features is None else torch.cat([points, features], dim=-1)
        B, N, _ = inp.shape
        C = self.cfg.hidden_dim
        if chunk_size is None:
            chunk_size = self.blocks[0].attn.tile_size

        # Initial embedding, chunked. Residual stream stored on CPU.
        x_state = torch.empty(B, N, C, dtype=dtype, device="cpu")
        for s in range(0, N, chunk_size):
            e = min(s + chunk_size, N)
            chunk = inp[:, s:e, :].to(device, non_blocking=True)
            emb = self.embed(chunk) + self.placeholder
            x_state[:, s:e, :].copy_(emb.detach(), non_blocking=True)

        cached: list[torch.Tensor] = []
        for blk in self.blocks:
            attn = blk.attn
            H, M = attn.heads, attn.slice_num

            # Pass 1: accumulate (s_raw, d) over chunks to build proj_s.
            s_raw = torch.zeros(B, H, M, C, device=device, dtype=dtype)
            d = torch.zeros(B, H, M, device=device, dtype=dtype)
            for s in range(0, N, chunk_size):
                e = min(s + chunk_size, N)
                x_chunk = x_state[:, s:e, :].to(device, non_blocking=True)
                h_chunk = blk.ln1(x_chunk)
                s_p, d_p = attn._slice_partial(h_chunk)
                s_raw += s_p
                d += d_p

            slice_tok = torch.einsum("bhmc,chd->bhmd", s_raw, attn.linear1_weight)
            slice_tok = slice_tok / (d.unsqueeze(-1) + 1e-5)
            slice_tok = slice_tok + attn.linear1_bias[None, :, None, :]
            q, k, v = attn.to_q(slice_tok), attn.to_k(slice_tok), attn.to_v(slice_tok)
            a = F.softmax(torch.matmul(q, k.transpose(-1, -2)) * attn.scale, dim=-1)
            s_attn = torch.matmul(a, v)
            proj_s = torch.einsum("bhmd,hdc->bhmc", s_attn, attn.to_out_weight)
            cached.append(proj_s)

            # Pass 2: deslice + MLP, write the updated chunk back to CPU.
            for s in range(0, N, chunk_size):
                e = min(s + chunk_size, N)
                x_chunk = x_state[:, s:e, :].to(device, non_blocking=True)
                h_chunk = blk.ln1(x_chunk)
                res = attn._deslice_partial(h_chunk, proj_s) + attn.to_out_bias
                y_chunk = x_chunk + res
                y_chunk = y_chunk + blk.mlp(blk.ln2(y_chunk))
                x_state[:, s:e, :].copy_(y_chunk.detach(), non_blocking=True)

        return cached

    @torch.no_grad()
    def decode_with_cache(
        self,
        points: torch.Tensor,
        cached: list[torch.Tensor],
        features: torch.Tensor | None = None,
        chunk_size: int | None = None,
    ) -> torch.Tensor:
        """Evaluate the model at arbitrary mesh points using cached slice states.

        Each chunk is run top-to-bottom through every block (using the layer's
        cached `proj_s`) before the next chunk starts, so GPU memory is bounded
        by `chunk_size · C` and the output tensor accumulates on CPU.
        """
        device = next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        inp = points if features is None else torch.cat([points, features], dim=-1)
        B, N, _ = inp.shape
        if chunk_size is None:
            chunk_size = self.blocks[0].attn.tile_size

        out = torch.empty(B, N, self.cfg.out_dim, dtype=dtype, device="cpu")
        for s in range(0, N, chunk_size):
            e = min(s + chunk_size, N)
            chunk = inp[:, s:e, :].to(device, non_blocking=True)
            x = self.embed(chunk) + self.placeholder
            for blk, proj_s in zip(self.blocks, cached):
                attn = blk.attn
                h = blk.ln1(x)
                res = attn._deslice_partial(h, proj_s) + attn.to_out_bias
                x = x + res
                x = x + blk.mlp(blk.ln2(x))
            y = self.head(x)
            out[:, s:e, :].copy_(y.detach(), non_blocking=True)
        return out


# =====================================================================
# Idle-GPU selection
# =====================================================================

def find_idle_gpus(
    n: int,
    max_memory_mb: int = 1000,
    max_util: int = 10,
) -> list[int]:
    """Return indices of `n` most-idle GPUs.

    A GPU is considered idle if its used memory is below `max_memory_mb` and
    its utilization is below `max_util` percent. Indices are sorted from most
    idle to least (primary key: memory used; tiebreak: utilization).

    Raises RuntimeError if fewer than `n` GPUs meet the criteria.
    """
    import subprocess

    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    except FileNotFoundError as e:
        raise RuntimeError("nvidia-smi not found; cannot detect idle GPUs") from e

    rows: list[tuple[int, int, int, int]] = []
    for line in out.strip().splitlines():
        idx, used, total, util = (int(x.strip()) for x in line.split(","))
        rows.append((idx, used, total, util))

    idle = [r for r in rows if r[1] <= max_memory_mb and r[3] <= max_util]
    if len(idle) < n:
        msg = (
            f"Only {len(idle)} idle GPUs (need {n}). "
            f"Thresholds: memory<= {max_memory_mb} MB, util<= {max_util}%. "
            f"Per-GPU snapshot: " + ", ".join(f"#{r[0]}({r[1]}MB/{r[3]}%)" for r in rows)
        )
        raise RuntimeError(msg)

    idle.sort(key=lambda r: (r[1], r[3]))
    return [r[0] for r in idle[:n]]


def select_idle_gpus(n: int = 4, **kwargs) -> int:
    """Pin this process to `n` idle GPUs via `CUDA_VISIBLE_DEVICES`.

    Must be called before any CUDA context is created (i.e., before
    `torch.cuda.*` allocations and before `Fabric.launch`). Fabric will then
    see exactly `n` GPUs numbered 0..n-1.

    Returns the count to pass as `devices=` in `TrainConfig`.
    """
    indices = find_idle_gpus(n, **kwargs)
    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in indices)
    print(f"[transolver3] Selected idle GPUs (physical indices): {indices}")
    return n


# =====================================================================
# PyTorch Lightning Fabric multi-GPU training
# =====================================================================

@dataclass
class TrainConfig:
    devices: int | str = "auto"
    accelerator: str = "auto"
    strategy: str = "ddp"
    precision: str = "bf16-mixed"     # Transolver-3: float16 or bfloat16 mixed
    lr: float = 1e-3                  # Transolver-3: swept in {1e-3..2e-5}
    weight_decay: float = 0.05        # Transolver-3: 0.05
    epochs: int = 500                 # Transolver-3: 500
    grad_accum: int = 1
    log_every: int = 10
    warmup_fraction: float = 0.05     # Transolver-3: 5% of total steps as linear warmup
    min_lr: float = 1e-6              # Transolver-3: cosine decay floor
    max_grad_norm: float | None = 1.0  # Transolver-3: clip at 1.0
    ckpt_path: str | None = "transolver3.ckpt"
    profile_dir: str | None = None     # if set, dump torch.profiler trace + sysstat CSV here
    profile_wait: int = 10             # torch.profiler schedule: skip these many steps
    profile_warmup: int = 2
    profile_active: int = 5


def compute_sample_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
    """Per-sample metrics on a `(B, N, C)` prediction.

    Returns a dict whose values are `(B,)` tensors. The primary metric reported
    by the Transolver / Transolver-3 papers is `rel_l2`, the per-sample relative
    L2 norm `‖pred − target‖₂ / ‖target‖₂`. We additionally report `rel_l1`,
    pointwise `mse` / `mae`, peak absolute error, and coefficient of
    determination `r²`. `rel_l2` and `r²` are scale-invariant, so values match
    whether `target` is in normalized or physical units.
    """
    eps = 1e-12
    flat_pred = pred.flatten(1).float()
    flat_targ = target.flatten(1).float()
    diff = flat_pred - flat_targ

    targ_l2 = flat_targ.norm(dim=1).clamp_min(eps)
    targ_l1 = flat_targ.abs().sum(dim=1).clamp_min(eps)
    targ_mean = flat_targ.mean(dim=1, keepdim=True)
    ss_tot = ((flat_targ - targ_mean) ** 2).sum(dim=1).clamp_min(eps)
    ss_res = (diff ** 2).sum(dim=1)

    return {
        "rel_l2": diff.norm(dim=1) / targ_l2,
        "rel_l1": diff.abs().sum(dim=1) / targ_l1,
        "mse": (diff ** 2).mean(dim=1),
        "mae": diff.abs().mean(dim=1),
        "max_err": diff.abs().max(dim=1).values,
        "r2": 1.0 - ss_res / ss_tot,
    }


def train(
    fabric_cfg: TrainConfig,
    model_cfg: Transolver3Config,
    build_dataloaders: Callable[[], tuple[Iterable, Iterable]],
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> None:
    """Train Transolver3 on multiple GPUs with Lightning Fabric.

    `build_dataloaders` is invoked inside the launched processes (per Fabric's
    notebook-safety guidance) and must return `(train_loader, val_loader)`. Each
    batch is expected to be `(points, features_or_None, targets)`.
    """
    import lightning as L

    fabric = L.Fabric(
        accelerator=fabric_cfg.accelerator,
        devices=fabric_cfg.devices,
        strategy=fabric_cfg.strategy,
        precision=fabric_cfg.precision,
    )
    fabric.launch(_train_impl, fabric_cfg, model_cfg, build_dataloaders, loss_fn)


def _train_impl(
    fabric,
    fabric_cfg: TrainConfig,
    model_cfg: Transolver3Config,
    build_dataloaders: Callable[[], tuple[Iterable, Iterable]],
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None,
) -> None:
    import json
    import time as _time
    from pathlib import Path as _Path

    # Reap-on-parent-death: if rank 0 dies abnormally (OOM, SIGSEGV, ...),
    # Lightning Fabric's subprocess_script launcher does NOT signal the rank
    # 1..N-1 children, so they keep spinning in NCCL collective until the
    # ~30-minute default timeout, holding 20+ GB each. PR_SET_PDEATHSIG hands
    # the kernel a SIGTERM to deliver to *this* process the moment its parent
    # exits. Linux only; harmless no-op elsewhere.
    if fabric.global_rank != 0:
        try:
            import ctypes, signal as _signal
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            PR_SET_PDEATHSIG = 1
            libc.prctl(PR_SET_PDEATHSIG, _signal.SIGTERM, 0, 0, 0)
        except Exception:
            pass

    if loss_fn is None:
        loss_fn = F.mse_loss

    fabric.seed_everything(42)
    train_loader, val_loader = build_dataloaders()
    train_loader = fabric.setup_dataloaders(train_loader)
    # Validation: each rank evaluates the full set (no DistributedSampler) so
    # metrics are computed on every val geometry exactly once and don't suffer
    # the duplicate-padding inflation that DistributedSampler applies when
    # `len(val) % world_size != 0` (10 samples / 4 GPUs).
    val_loader = fabric.setup_dataloaders(val_loader, use_distributed_sampler=False)

    target_stats = {
        "mean": float(getattr(train_loader.dataset, "target_mean", 0.0)),
        "std": float(getattr(train_loader.dataset, "target_std", 1.0)),
    }
    fabric.print(f"target_stats: mean={target_stats['mean']:.4e} std={target_stats['std']:.4e}")

    model = Transolver3(model_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=fabric_cfg.lr, weight_decay=fabric_cfg.weight_decay)
    model, optimizer = fabric.setup(model, optimizer)

    # Transolver-3 schedule: 5% linear warmup, then cosine decay from `lr` to `min_lr`.
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, fabric_cfg.grad_accum)))
    total_steps = steps_per_epoch * fabric_cfg.epochs
    warmup_steps = max(1, int(round(total_steps * fabric_cfg.warmup_fraction)))
    min_ratio = fabric_cfg.min_lr / fabric_cfg.lr

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cos = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cos

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    fabric.print(
        f"schedule: total_steps={total_steps} warmup_steps={warmup_steps} "
        f"max_lr={fabric_cfg.lr:.2e} min_lr={fabric_cfg.min_lr:.2e}"
    )

    from dataclasses import asdict
    state = {
        "model": model,
        "optimizer": optimizer,
        "scheduler": scheduler,
        "epoch": 0,
        "model_cfg": asdict(model_cfg),
        "target_stats": target_stats,
    }

    # ---- Profiling setup (no-op when profile_dir is None) -----------------
    profile_dir = _Path(fabric_cfg.profile_dir) if fabric_cfg.profile_dir else None
    prof = None
    sampler = None
    if profile_dir is not None:
        profile_dir.mkdir(parents=True, exist_ok=True)
        prof = torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            schedule=torch.profiler.schedule(
                wait=fabric_cfg.profile_wait,
                warmup=fabric_cfg.profile_warmup,
                active=fabric_cfg.profile_active,
                repeat=1,
            ),
            on_trace_ready=torch.profiler.tensorboard_trace_handler(
                str(profile_dir),
                worker_name=f"rank{fabric.global_rank}",
            ),
            record_shapes=False,
            with_stack=False,
        )
        if fabric.is_global_zero:
            from profiling import SystemSampler
            sampler = SystemSampler(profile_dir / "sysstat.csv", period_s=1.0)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    wall_start = _time.time()
    if sampler is not None:
        sampler.start()
    if prof is not None:
        prof.start()

    last_epoch_completed = 0
    try:
        for epoch in range(fabric_cfg.epochs):
            model.train()
            for step, batch in enumerate(train_loader):
                points, features, targets = batch
                is_accumulating = (step + 1) % fabric_cfg.grad_accum != 0
                with fabric.no_backward_sync(model, enabled=is_accumulating):
                    pred = model(points, features)
                    loss = loss_fn(pred, targets) / fabric_cfg.grad_accum
                    fabric.backward(loss)
                if not is_accumulating:
                    if fabric_cfg.max_grad_norm is not None:
                        fabric.clip_gradients(model, optimizer, max_norm=fabric_cfg.max_grad_norm)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                if step % fabric_cfg.log_every == 0:
                    lr_now = scheduler.get_last_lr()[0]
                    fabric.print(
                        f"epoch {epoch} step {step} loss {loss.item() * fabric_cfg.grad_accum:.4e} lr {lr_now:.2e}"
                    )
                if prof is not None:
                    prof.step()

            model.eval()
            per_sample: dict[str, list[torch.Tensor]] = {}
            with torch.no_grad():
                for batch in val_loader:
                    points, features, targets = batch
                    pred = model(points, features)
                    m = compute_sample_metrics(pred, targets)
                    for k, v in m.items():
                        per_sample.setdefault(k, []).append(v.detach())

            flat = {k: torch.cat(vs, dim=0) for k, vs in per_sample.items()}
            report = {
                "rel_l2": flat["rel_l2"].mean().item(),
                "rel_l1": flat["rel_l1"].mean().item(),
                "mse": flat["mse"].mean().item(),
                "mae": flat["mae"].mean().item(),
                "max_err": flat["max_err"].max().item(),
                "r2": flat["r2"].mean().item(),
            }
            fabric.print(
                f"epoch {epoch} | rel_l2 {report['rel_l2']:.4e} | rel_l1 {report['rel_l1']:.4e} | "
                f"r2 {report['r2']:.4f} | mse {report['mse']:.4e} | mae {report['mae']:.4e} | "
                f"max_err {report['max_err']:.4e}"
            )

            state["epoch"] = epoch + 1
            if fabric_cfg.ckpt_path:
                fabric.save(fabric_cfg.ckpt_path, state)
            last_epoch_completed = epoch + 1
    finally:
        if prof is not None:
            try:
                prof.stop()
            except Exception as e:
                fabric.print(f"[profile] prof.stop() raised: {e!r}")
        if sampler is not None:
            sampler.stop()
        if profile_dir is not None:
            wall_s = _time.time() - wall_start
            peak_mb = (
                torch.cuda.max_memory_allocated() / (1024 ** 2)
                if torch.cuda.is_available() else 0.0
            )
            rank_summary = {
                "rank": fabric.global_rank,
                "world_size": fabric.world_size,
                "peak_cuda_mb": round(peak_mb, 1),
                "wall_s": round(wall_s, 1),
                "epochs_completed": last_epoch_completed,
                "epochs_requested": fabric_cfg.epochs,
                "n_layers": model_cfg.n_layers,
                "tile_size": model_cfg.tile_size,
                "hidden_dim": model_cfg.hidden_dim,
                "slice_num": model_cfg.slice_num,
                "precision": fabric_cfg.precision,
            }
            with open(profile_dir / f"rank{fabric.global_rank}_summary.json", "w") as fh:
                json.dump(rank_summary, fh, indent=2)
