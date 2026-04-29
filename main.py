"""Transolver-3 CLI: training (multi-GPU via Fabric) and STL→VTP inference."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

# Use TF32 for fp32 matmuls on Tensor-Core GPUs (Ampere+). Trades a few bits of
# mantissa precision for a large throughput gain on Linear/einsum, and also
# silences the "you should set float32_matmul_precision" startup warning.
torch.set_float32_matmul_precision("high")

from model import (
    TrainConfig,
    Transolver3,
    Transolver3Config,
    select_idle_gpus,
    train as run_train,
)
from prepare import DatasetConfig, make_dataloaders, predict_stl_to_vtp


# --------------------------------------------------------------------------- #
# train                                                                       #
# --------------------------------------------------------------------------- #

def cmd_train(args: argparse.Namespace) -> None:
    # Fabric's subprocess_script launcher re-executes this script for ranks 1..N-1.
    # Only the parent process (no LOCAL_RANK yet) should pick idle GPUs and write
    # CUDA_VISIBLE_DEVICES; children inherit it via the subprocess env. If every
    # rank ran the selection independently they'd race against each other's GPU
    # load and end up with disjoint visible-device sets, causing NCCL's
    # "Duplicate GPU detected" error during DDP init.
    is_subprocess = "LOCAL_RANK" in os.environ

    # Parent-only safeguard: when this process exits (cleanly OR after an
    # uncaught Python exception like OOM), make sure no DDP rank worker keeps
    # spinning. Lightning Fabric does not always reap them, and a worker stuck
    # in NCCL collective will hold 20+ GB until NCCL_TIMEOUT (~30 min). This
    # complements PR_SET_PDEATHSIG inside _train_impl: PDEATHSIG handles a
    # parent SIGSEGV/SIGKILL, this handles a clean Python shutdown.
    if not is_subprocess:
        import atexit
        import signal as _signal

        def _reap_train_children() -> None:
            try:
                import psutil
                me = psutil.Process(os.getpid())
                kids = me.children(recursive=True)
            except Exception:
                return
            if not kids:
                return
            for c in kids:
                try:
                    c.send_signal(_signal.SIGTERM)
                except Exception:
                    pass
            try:
                psutil.wait_procs(kids, timeout=3)
            except Exception:
                pass
            for c in kids:
                try:
                    if c.is_running():
                        c.kill()
                except Exception:
                    pass

        atexit.register(_reap_train_children)

    n_devices: int | str
    if args.auto_idle and not is_subprocess:
        n_devices = select_idle_gpus(args.devices, max_memory_mb=args.idle_mem_mb, max_util=args.idle_util)
    else:
        n_devices = args.devices

    fabric_cfg = TrainConfig(
        devices=n_devices,
        accelerator="cuda" if torch.cuda.is_available() else "cpu",
        strategy=args.strategy,
        precision=args.precision,
        lr=args.lr,
        weight_decay=args.weight_decay,
        epochs=args.epochs,
        grad_accum=args.grad_accum,
        log_every=args.log_every,
        warmup_fraction=args.warmup_fraction,
        min_lr=args.min_lr,
        max_grad_norm=(args.max_grad_norm if args.max_grad_norm > 0 else None),
        ckpt_path=args.ckpt,
        profile_dir=args.profile_dir,
        profile_wait=args.profile_wait,
        profile_warmup=args.profile_warmup,
        profile_active=args.profile_active,
    )
    model_cfg = Transolver3Config(
        space_dim=3,
        fun_dim=0,
        out_dim=1,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        heads=args.heads,
        dim_head=args.dim_head,
        slice_num=args.slice_num,
        mlp_ratio=args.mlp_ratio,
        dropout=args.dropout,
        tile_size=args.tile_size,
        use_checkpoint=not args.no_grad_ckpt,
    )
    ds_cfg = DatasetConfig(
        vtk_dir=args.vtk_dir,
        cache_dir=args.cache_dir,
        n_subsample=args.n_subsample,
        n_val=args.n_val,
        seed=args.seed,
    )

    def build_dataloaders():
        return make_dataloaders(ds_cfg, batch_size=args.batch_size, num_workers=args.num_workers)

    run_train(fabric_cfg, model_cfg, build_dataloaders)


# --------------------------------------------------------------------------- #
# infer                                                                       #
# --------------------------------------------------------------------------- #

def _load_model(
    ckpt_path: str,
    device: torch.device,
    tile_size_override: int | None = None,
) -> tuple[Transolver3, Transolver3Config, dict]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if "model_cfg" not in ckpt:
        raise RuntimeError(
            f"Checkpoint {ckpt_path} has no `model_cfg` field; was it produced by this codebase?"
        )
    cfg = Transolver3Config(**ckpt["model_cfg"])
    if tile_size_override is not None:
        # tile_size only controls iteration granularity inside PhysicsAttention;
        # weights are unaffected, so the state_dict load that follows is safe.
        cfg.tile_size = tile_size_override
    model = Transolver3(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, cfg, ckpt


def cmd_infer(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _, ckpt = _load_model(args.ckpt, device, tile_size_override=args.tile_size)

    stats = ckpt.get("target_stats")
    if not stats or "mean" not in stats or "std" not in stats:
        raise RuntimeError(
            f"Checkpoint {args.ckpt} has no `target_stats`; "
            "retrain or pass z-score stats explicitly via DatasetConfig."
        )
    ds_cfg = DatasetConfig(pressure_mean=float(stats["mean"]), pressure_std=float(stats["std"]))

    src = Path(args.stl)
    if src.is_dir():
        stl_paths = sorted(src.glob("*.stl"))
        if not stl_paths:
            raise FileNotFoundError(f"No .stl files found in {src}")
    else:
        stl_paths = [src]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    profiler = None
    if args.profile_dir:
        from profiling import InferenceProfiler
        profile_dir = Path(args.profile_dir)
        profile_dir.mkdir(parents=True, exist_ok=True)
        profiler = InferenceProfiler(profile_dir / "results.csv")

    mode = ("cache" if args.use_cache else "forward")
    chunk = args.chunk_size if args.use_cache else ""

    try:
        for stl_path in stl_paths:
            out_path = out_dir / (stl_path.stem + "_pred.vtp")
            n_points = ""
            if profiler is not None:
                # Best-effort point count for the CSV row.
                try:
                    import pyvista as _pv
                    n_points = int(_pv.read(str(stl_path)).n_points)
                except Exception:
                    n_points = ""
                with profiler.measure(
                    stl=stl_path.name, mode=mode, chunk_size=chunk, n_points=n_points
                ):
                    predict_stl_to_vtp(
                        model, str(stl_path), str(out_path),
                        cfg=ds_cfg, device=device,
                        use_cache=args.use_cache, chunk_size=args.chunk_size,
                    )
            else:
                predict_stl_to_vtp(
                    model, str(stl_path), str(out_path),
                    cfg=ds_cfg, device=device,
                    use_cache=args.use_cache, chunk_size=args.chunk_size,
                )
            print(f"{stl_path.name} -> {out_path}")
    finally:
        if profiler is not None:
            profiler.close()


# --------------------------------------------------------------------------- #
# CLI plumbing                                                                #
# --------------------------------------------------------------------------- #

def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--n-layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--dim-head", type=int, default=32)
    p.add_argument("--slice-num", type=int, default=64)
    p.add_argument("--mlp-ratio", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--tile-size", type=int, default=65536)
    p.add_argument("--no-grad-ckpt", action="store_true",
                   help="Disable gradient checkpointing inside Physics-Attention")


def main() -> None:
    p = argparse.ArgumentParser(prog="transolver3")
    sub = p.add_subparsers(dest="cmd", required=True)

    # train ---------------------------------------------------------------
    pt = sub.add_parser("train", help="Train Transolver-3 (multi-GPU via Fabric)")
    pt.add_argument("--vtk-dir", default="dataset/vtk")
    pt.add_argument("--cache-dir", default="dataset/cache")
    pt.add_argument("--n-subsample", type=int, default=200_000,
                    help="Random points per geometry per training step")
    pt.add_argument("--n-val", type=int, default=10,
                    help="Number of validation geometries (Transolver++ uses 10)")
    pt.add_argument("--seed", type=int, default=0)

    pt.add_argument("--batch-size", type=int, default=1)        # Transolver-3: bs=1
    pt.add_argument("--num-workers", type=int, default=4)
    pt.add_argument("--epochs", type=int, default=500)           # Transolver-3: 500
    pt.add_argument("--lr", type=float, default=1e-3)            # Transolver-3 sweep top
    pt.add_argument("--weight-decay", type=float, default=0.05)  # Transolver-3: 0.05
    pt.add_argument("--grad-accum", type=int, default=1)
    pt.add_argument("--log-every", type=int, default=10)
    pt.add_argument("--warmup-fraction", type=float, default=0.05,
                    help="Fraction of total steps used as linear warmup (Transolver-3: 0.05)")
    pt.add_argument("--min-lr", type=float, default=1e-6,
                    help="Final cosine-decay floor (Transolver-3: 1e-6)")
    pt.add_argument("--max-grad-norm", type=float, default=1.0,
                    help="Global grad-norm clip threshold; pass 0 to disable")

    pt.add_argument("--devices", type=int, default=4)
    pt.add_argument("--auto-idle", action="store_true",
                    help="Auto-pick idle GPUs via nvidia-smi before launching Fabric")
    pt.add_argument("--idle-mem-mb", type=int, default=1000)
    pt.add_argument("--idle-util", type=int, default=10)
    pt.add_argument("--strategy", default="ddp")
    pt.add_argument("--precision", default="bf16-mixed")
    pt.add_argument("--ckpt", default="transolver3.ckpt")
    pt.add_argument("--profile-dir", default=None,
                    help="If set, dump torch.profiler trace + sysstat.csv + per-rank summary here")
    pt.add_argument("--profile-wait", type=int, default=10,
                    help="torch.profiler schedule: skip these many initial steps")
    pt.add_argument("--profile-warmup", type=int, default=2)
    pt.add_argument("--profile-active", type=int, default=5)
    _add_model_args(pt)
    pt.set_defaults(func=cmd_train)

    # infer ---------------------------------------------------------------
    pi = sub.add_parser("infer", help="Run inference on STL meshes, save as VTP")
    pi.add_argument("--ckpt", required=True, help="Checkpoint produced by `train`")
    pi.add_argument("--stl", required=True, help="STL file or directory containing .stl files")
    pi.add_argument("--out-dir", default="out")
    pi.add_argument("--use-cache", action="store_true",
                    help="Stream the full mesh through encode_states + decode_with_cache, "
                         "offloading the residual stream to CPU between layers (Transolver-3 §3.3). "
                         "Required for meshes whose (N, C) residual stream alone exceeds VRAM.")
    pi.add_argument("--chunk-size", type=int, default=None,
                    help="Mesh chunk size for cached inference (defaults to the model's tile_size). "
                         "Lower this if --use-cache still OOMs.")
    pi.add_argument("--tile-size", type=int, default=None,
                    help="Override the model's tile_size at inference time. Affects only the "
                         "non-cache forward path's per-tile iteration granularity (no effect on "
                         "weights or output). Useful for sweeping the time/memory tradeoff.")
    pi.add_argument("--profile-dir", default=None,
                    help="If set, append per-STL wall time / CUDA peak / RAM peak to "
                         "<dir>/results.csv via InferenceProfiler.")
    pi.set_defaults(func=cmd_infer)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
