"""DrivAerNet surface-pressure dataset for Transolver-3.

Training labels live in `dataset/vtk/*.vtk` (PolyData, `point_data["p"]` =
surface pressure in Pa). Inference geometries live in `dataset/stl/*.stl`
(coords only). Because the model is geometry-general — it consumes per-point
coordinates and predicts a per-point field — the same network trained on the
~450k-point VTK meshes can be evaluated on the ~210k-point STL meshes (or any
other discretization of the same geometry) directly.

This module provides:
- `DrivAerSurfacePressure`: training/validation dataset built from `vtk/`.
- `make_dataloaders`: factory used by `model.train(...)`.
- `load_stl_for_inference`: returns normalized points and the inverse transform
  needed to map predictions back to physical units / coordinates.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


@dataclass
class DatasetConfig:
    vtk_dir: str = "dataset/vtk"
    stl_dir: str = "dataset/stl"
    cache_dir: str | None = "dataset/cache"  # set None to disable .npz caching
    n_subsample: int = 200_000               # points per training sample
    pressure_mean: float | None = None       # auto-computed from training set if None
    pressure_std: float | None = None        # auto-computed from training set if None
    n_val: int = 10                          # 190 train / 10 val (Transolver++ setting)
    seed: int = 0


# --------------------------------------------------------------------------- #
# IO helpers                                                                  #
# --------------------------------------------------------------------------- #

def _read_vtk(path: str) -> tuple[np.ndarray, np.ndarray]:
    import pyvista as pv

    mesh = pv.read(path)
    pts = np.asarray(mesh.points, dtype=np.float32)
    p = np.asarray(mesh.point_data["p"], dtype=np.float32).reshape(-1, 1)
    return pts, p


def _read_stl(path: str) -> np.ndarray:
    import pyvista as pv

    mesh = pv.read(path)
    return np.asarray(mesh.points, dtype=np.float32)


def _load_or_cache_vtk(vtk_path: str, cache_dir: str | None) -> tuple[np.ndarray, np.ndarray]:
    if cache_dir is None:
        return _read_vtk(vtk_path)
    os.makedirs(cache_dir, exist_ok=True)
    cpath = os.path.join(cache_dir, Path(vtk_path).stem + ".npz")
    if os.path.exists(cpath):
        d = np.load(cpath)
        return d["pts"], d["p"]
    pts, p = _read_vtk(vtk_path)
    np.savez(cpath, pts=pts, p=p)
    return pts, p


def _compute_pressure_stats(files: list[str], cache_dir: str | None) -> tuple[float, float]:
    """Streaming mean/std of `point_data["p"]` across the given files.

    Cached to `<cache_dir>/p_stats.npz` so subsequent runs (and the other DDP
    ranks during the same run) skip the recomputation. Atomic file replace
    avoids the rare case where two ranks finish simultaneously and one reads
    a half-written file.
    """
    cpath = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        cpath = os.path.join(cache_dir, "p_stats.npz")
        if os.path.exists(cpath):
            d = np.load(cpath)
            return float(d["mean"]), float(d["std"])

    n = 0
    s = 0.0
    s2 = 0.0
    for f in files:
        _, p = _load_or_cache_vtk(f, cache_dir)
        p64 = p.astype(np.float64).reshape(-1)
        n += int(p64.size)
        s += float(p64.sum())
        s2 += float((p64 * p64).sum())

    mean = s / max(n, 1)
    var = max(s2 / max(n, 1) - mean * mean, 1e-12)
    std = float(np.sqrt(var))

    if cpath is not None:
        # np.savez auto-appends ".npz" if missing — so the tmp name must already
        # end in ".npz", otherwise the actual file lands at "<tmp>.npz" and the
        # subsequent os.replace(tmp, cpath) raises FileNotFoundError.
        tmp = f"{cpath}.tmp{os.getpid()}.npz"
        np.savez(tmp, mean=mean, std=std, n=n)
        os.replace(tmp, cpath)
    return float(mean), std


def _normalize_points(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Center on mean and scale so max radius = 1. Returns (pts_norm, center, radius)."""
    center = pts.mean(axis=0, keepdims=True).astype(np.float32)
    centered = pts - center
    radius = float(np.linalg.norm(centered, axis=-1).max())
    return (centered / max(radius, 1e-6)).astype(np.float32), center, radius


# --------------------------------------------------------------------------- #
# Training / validation dataset (VTK with pressure labels)                    #
# --------------------------------------------------------------------------- #

class DrivAerSurfacePressure(Dataset):
    """Yields `(points, features, target)`.

    Shapes:
        points   (n, 3) float32 — normalized coordinates
        features (n, 0) float32 — empty placeholder (cat-friendly with `points`)
        target   (n, 1) float32 — pressure / `pressure_scale`

    During training `n == cfg.n_subsample` so a batch collates cleanly.
    During validation the full mesh is returned (use `batch_size=1`).
    """

    def __init__(self, files: list[str], cfg: DatasetConfig, train: bool):
        if cfg.pressure_mean is None or cfg.pressure_std is None:
            raise ValueError(
                "DatasetConfig.pressure_mean/std must be set before constructing the dataset; "
                "call make_dataloaders(...) which auto-computes them, or pass explicit values."
            )
        self.files = files
        self.cfg = cfg
        self.train = train
        self.target_mean = float(cfg.pressure_mean)
        self.target_std = float(cfg.pressure_std)

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pts, p = _load_or_cache_vtk(self.files[idx], self.cfg.cache_dir)
        pts, _, _ = _normalize_points(pts)
        p = (p - self.target_mean) / self.target_std

        if self.train and pts.shape[0] > self.cfg.n_subsample:
            sel = np.random.choice(pts.shape[0], self.cfg.n_subsample, replace=False)
            pts = pts[sel]
            p = p[sel]

        points = torch.from_numpy(np.ascontiguousarray(pts))
        target = torch.from_numpy(np.ascontiguousarray(p))
        features = torch.empty(points.shape[0], 0, dtype=torch.float32)
        return points, features, target


def _split_files(cfg: DatasetConfig) -> tuple[list[str], list[str]]:
    files = sorted(str(p) for p in Path(cfg.vtk_dir).glob("*.vtk"))
    if not files:
        raise FileNotFoundError(f"No .vtk files found in {cfg.vtk_dir}")
    rng = np.random.default_rng(cfg.seed)
    perm = rng.permutation(len(files))
    n_val = min(cfg.n_val, len(files) - 1)
    val_set = set(perm[:n_val].tolist())
    train_files = [f for i, f in enumerate(files) if i not in val_set]
    val_files = [f for i, f in enumerate(files) if i in val_set]
    return train_files, val_files


def make_dataloaders(
    cfg: DatasetConfig | None = None,
    batch_size: int = 1,
    num_workers: int = 4,
) -> tuple[DataLoader, DataLoader]:
    from dataclasses import replace

    cfg = cfg or DatasetConfig()
    train_files, val_files = _split_files(cfg)

    # Auto-compute z-score stats from the TRAIN split only (no val leakage).
    if cfg.pressure_mean is None or cfg.pressure_std is None:
        mean, std = _compute_pressure_stats(train_files, cfg.cache_dir)
        cfg = replace(cfg, pressure_mean=mean, pressure_std=std)

    train_ds = DrivAerSurfacePressure(train_files, cfg, train=True)
    val_ds = DrivAerSurfacePressure(val_files, cfg, train=False)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    # Each car has a different point count → val batch_size must be 1.
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=max(1, num_workers // 2),
        pin_memory=True,
        persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader


# --------------------------------------------------------------------------- #
# STL inference                                                               #
# --------------------------------------------------------------------------- #

@dataclass
class StlSample:
    points: torch.Tensor       # (1, n, 3) float32, normalized
    features: torch.Tensor     # (1, n, 0) float32
    center: np.ndarray         # (1, 3) float32
    radius: float              # scalar
    pressure_mean: float
    pressure_std: float
    raw_points: np.ndarray     # (n, 3) float32, original physical coords

    def denormalize_pressure(self, pred: torch.Tensor) -> torch.Tensor:
        """Map z-scored model output back to Pa."""
        return pred * self.pressure_std + self.pressure_mean


def _require_stats(cfg: DatasetConfig) -> tuple[float, float]:
    if cfg.pressure_mean is None or cfg.pressure_std is None:
        raise ValueError(
            "DatasetConfig.pressure_mean/std are unset. For inference, load them from the training "
            "checkpoint (`ckpt['target_stats']`) and pass via DatasetConfig."
        )
    return float(cfg.pressure_mean), float(cfg.pressure_std)


@torch.no_grad()
def predict_stl_to_vtp(
    model: torch.nn.Module,
    stl_path: str,
    out_path: str,
    cfg: DatasetConfig | None = None,
    device: str | torch.device | None = None,
    use_cache: bool = False,
    chunk_size: int | None = None,
) -> str:
    """Run full-mesh inference on an STL and save predictions as VTP.

    Two paths:
      - Default (`use_cache=False`): single forward over all points. Geometry
        slice tiling inside `PhysicsAttention` bounds memory within each block,
        but the residual stream `(B, N, C)` is held on GPU across blocks. Fine
        for a few hundred thousand points.
      - `use_cache=True`: streams mesh chunks through `encode_states` +
        `decode_with_cache`, offloading the residual stream to CPU between
        layers. Peak GPU memory becomes `chunk_size · C`, which is what the
        paper's Section 3.3 caching is for. Use this for industrial-scale
        meshes that don't fit a plain forward.

    Returns the output path.
    """
    import pyvista as pv

    cfg = cfg or DatasetConfig()
    p_mean, p_std = _require_stats(cfg)

    mesh = pv.read(stl_path)
    raw_points = np.asarray(mesh.points, dtype=np.float32)
    norm_points, _, _ = _normalize_points(raw_points)

    if device is None:
        device = next(model.parameters()).device

    was_training = model.training
    model.eval()

    if use_cache:
        # Keep inputs on CPU; the cached path streams chunks to GPU itself.
        points = torch.from_numpy(norm_points).unsqueeze(0)
        features = torch.empty(1, points.shape[1], 0, dtype=torch.float32)
        cached = model.encode_states(points, features, chunk_size=chunk_size)
        pred = model.decode_with_cache(points, cached, features, chunk_size=chunk_size)
    else:
        points = torch.from_numpy(norm_points).unsqueeze(0).to(device)
        features = torch.empty(1, points.shape[1], 0, dtype=torch.float32, device=device)
        pred = model(points, features)

    if was_training:
        model.train()

    pred_pa = (pred * p_std + p_mean).squeeze(0).squeeze(-1).cpu().numpy()
    mesh.point_data["p"] = pred_pa.astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    mesh.save(out_path)
    return out_path


def load_stl_for_inference(stl_path: str, cfg: DatasetConfig | None = None) -> StlSample:
    """Load an STL surface mesh for inference.

    The model was trained on VTK-discretized DrivAer geometries, but a Transolver
    learns the underlying continuous geometry → field mapping rather than a
    fixed mesh, so it can be evaluated on the corresponding STL mesh directly
    (Transolver-3 §3.2). Coordinates are normalized with the same per-sample
    procedure used during training; the returned `StlSample` carries the inverse
    transform needed to push predictions back to physical units.
    """
    cfg = cfg or DatasetConfig()
    p_mean, p_std = _require_stats(cfg)
    raw = _read_stl(stl_path)
    norm, center, radius = _normalize_points(raw)
    points = torch.from_numpy(norm).unsqueeze(0)
    features = torch.empty(1, points.shape[1], 0, dtype=torch.float32)
    return StlSample(
        points=points,
        features=features,
        center=center,
        radius=radius,
        pressure_mean=p_mean,
        pressure_std=p_std,
        raw_points=raw,
    )
