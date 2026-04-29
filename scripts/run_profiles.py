#!/usr/bin/env python
"""End-to-end profiling matrix runner for Transolver-3.

Invoked once and runs every training + inference combination defined below.
Each cell is a separate `uv run main.py ...` subprocess so that a crash (OOM,
shape mismatch, etc.) in one cell only fails that cell — the script keeps
going and records the failure in the final report.

Usage:
    uv run scripts/run_profiles.py [--devices 4] [--epochs 4] \
        [--out-dir out/profile] [--n-infer-samples 5] \
        [--skip-train] [--skip-infer]

Artifacts:
    out/profile/
        ckpt/<run>.ckpt
        train/<run>/{trace files, sysstat.csv, rankN_summary.json, stdout.log}
        infer/<run>/{results.csv, vtp/}
        report.md           — aggregated summary (this is what to read)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import signal as _signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import psutil


# --------------------------------------------------------------------------- #
# Matrix definitions                                                          #
# --------------------------------------------------------------------------- #

@dataclass
class TrainCell:
    name: str
    n_layers: int
    n_subsample: int
    tile_size: int
    env: dict | None = None  # extra env vars to set for this cell's subprocess


TRAIN_MATRIX: list[TrainCell] = [
    TrainCell("L16-N200k", n_layers=16, n_subsample=200_000, tile_size=65_536),
    TrainCell("L24-N200k", n_layers=24, n_subsample=200_000, tile_size=65_536),
    TrainCell("L24-N100k", n_layers=24, n_subsample=100_000, tile_size=65_536),
    TrainCell("L24-N200k-T16k", n_layers=24, n_subsample=200_000, tile_size=16_384),
    TrainCell("L24-N200k-T131k", n_layers=24, n_subsample=200_000, tile_size=131_072),
    TrainCell("L24-N150k", n_layers=24, n_subsample=150_000, tile_size=65_536),
    # Same as L24-N150k but with PyTorch's expandable-segments allocator, which
    # the prior run's OOM diagnostic flagged as potentially recoverable
    # ("2.00 GiB reserved but unallocated").
    TrainCell(
        "L24-N150k-exp", n_layers=24, n_subsample=150_000, tile_size=65_536,
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    ),
    TrainCell(
        "L24-N200k-exp", n_layers=24, n_subsample=200_000, tile_size=65_536,
        env={"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"},
    ),
]

INFER_CHUNK_SIZES = [16_384, 32_768, 65_536, 131_072, 262_144]
INFER_MODES: list[tuple[str, int | None]] = (
    [("forward", None)] + [("cache", cs) for cs in INFER_CHUNK_SIZES]
)


# --------------------------------------------------------------------------- #
# Helpers                                                                     #
# --------------------------------------------------------------------------- #

REPO_ROOT = Path(__file__).resolve().parent.parent


def _find_orphan_workers() -> list[psutil.Process]:
    """Return Processes that look like our own train workers but aren't us.

    Detects:
      - python interpreter
      - some argv element ends with "main.py" (matches absolute or relative path)
      - "train" appears as its own argv token

    Token matching (vs substring) avoids false-positives like a shell whose
    eval string happens to contain "main.py train".
    """
    own_pid = os.getpid()
    own_ppid = os.getppid()
    matches: list[psutil.Process] = []
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            if proc.info["pid"] in (own_pid, own_ppid):
                continue
            cmd = proc.info.get("cmdline") or []
            if len(cmd) < 2:
                continue
            name = (proc.info.get("name") or "").lower()
            if not name.startswith("python"):
                continue
            if not any(isinstance(c, str) and c.endswith("main.py") for c in cmd):
                continue
            if "train" not in cmd:
                continue
            matches.append(proc)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return matches


def _kill_processes(procs: list[psutil.Process], grace_s: float = 5.0) -> None:
    """SIGTERM, wait, then SIGKILL any survivors. Idempotent / safe on empty."""
    for p in procs:
        try:
            p.send_signal(_signal.SIGTERM)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    deadline = time.time() + grace_s
    while time.time() < deadline:
        if all(not p.is_running() for p in procs):
            return
        time.sleep(0.2)
    for p in procs:
        try:
            if p.is_running():
                p.send_signal(_signal.SIGKILL)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass


def _ensure_clean_gpus(label: str) -> None:
    """Kill any of our own straggler workers before launching a new cell.

    These can accumulate when a prior cell OOMed: the parent exits cleanly
    but children stuck in a NCCL collective receive SIGTERM only after their
    CUDA call returns. Per-cell pre-flight guarantees the next cell starts
    on a clean slate.

    Always auto-kills (the matching pattern guarantees these are our own
    train workers — they couldn't be a legitimate concurrent run started
    by a different command).
    """
    orphans = _find_orphan_workers()
    if not orphans:
        return
    listing = ", ".join(f"PID {p.pid}" for p in orphans)
    print(f"[runner] {label}: killing {len(orphans)} straggler worker(s): {listing}",
          flush=True)
    _kill_processes(orphans)
    time.sleep(2)
    remaining = _find_orphan_workers()
    if remaining:
        print(f"[runner] {label}: WARNING {len(remaining)} stragglers survived SIGKILL",
              flush=True)


def _run(cmd: list[str], log_path: Path, timeout: float | None = None,
         env_extra: dict | None = None) -> tuple[int, str]:
    """Run a subprocess, tee stdout+stderr to log_path. Return (rc, tail)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = None
    if env_extra:
        env = {**os.environ, **env_extra}
    with open(log_path, "w") as f:
        if env_extra:
            f.write(f"[runner] env_extra: {env_extra}\n")
        try:
            p = subprocess.run(
                cmd, stdout=f, stderr=subprocess.STDOUT,
                cwd=REPO_ROOT, timeout=timeout, text=True, env=env,
            )
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = -1
        except Exception as e:
            f.write(f"\n[runner] subprocess raised: {e!r}\n")
            rc = -2
    try:
        tail_lines = log_path.read_text(errors="replace").splitlines()[-30:]
        tail = "\n".join(tail_lines)
    except Exception:
        tail = ""
    return rc, tail


def _classify_failure(tail: str) -> str:
    if "OutOfMemoryError" in tail or "CUDA out of memory" in tail:
        return "OOM"
    if "RuntimeError" in tail:
        return "RuntimeError"
    return "error"


# --------------------------------------------------------------------------- #
# Train + Infer cells                                                         #
# --------------------------------------------------------------------------- #

def _read_rank_summaries(profile_dir: Path) -> list[dict]:
    rank_summaries = []
    for f in sorted(profile_dir.glob("rank*_summary.json")):
        try:
            rank_summaries.append(json.loads(f.read_text()))
        except Exception:
            pass
    return rank_summaries


def run_train(cell: TrainCell, args, ckpt_path: Path, profile_dir: Path) -> dict:
    # --force: wipe the prior cell artifacts before rerunning, otherwise stale
    # rank summaries / partial ckpts leak into the regenerated report.
    if args.force:
        if profile_dir.exists():
            shutil.rmtree(profile_dir)
        if ckpt_path.exists():
            ckpt_path.unlink()

    # Append-mode: if the ckpt already exists AND a prior rank summary says all
    # requested epochs finished, replay the prior result without rerunning.
    # Partial ckpts (saved before an OOM in a later epoch) DO get retried.
    if not args.force and ckpt_path.exists():
        rank_summaries = _read_rank_summaries(profile_dir)
        completed = (
            rank_summaries
            and all(s.get("epochs_completed", 0) >= s.get("epochs_requested", 1)
                    for s in rank_summaries)
        )
        if completed:
            print(f"[train] {cell.name} → SKIP (ckpt exists, all epochs done)", flush=True)
            return {
                "cell": cell,
                "ok": True,
                "rc": 0,
                "duration_s": 0.0,
                "ckpt": str(ckpt_path),
                "rank_summaries": rank_summaries,
                "error": "",
                "tail": "",
                "skipped": True,
            }
        else:
            done = rank_summaries[0].get("epochs_completed", 0) if rank_summaries else 0
            print(f"[train] {cell.name} → RERUN (partial ckpt, only {done} epochs)",
                  flush=True)

    # Per-cell pre-flight: kill any stragglers from the previous cell before
    # launching this one, so --auto-idle can find enough free GPUs.
    _ensure_clean_gpus(cell.name)

    profile_dir.mkdir(parents=True, exist_ok=True)
    log_path = profile_dir / "stdout.log"
    cmd = [
        "uv", "run", "main.py", "train",
        "--auto-idle", "--devices", str(args.devices),
        "--idle-mem-mb", str(args.idle_mem_mb),
        "--epochs", str(args.epochs),
        "--n-layers", str(cell.n_layers),
        "--n-subsample", str(cell.n_subsample),
        "--tile-size", str(cell.tile_size),
        "--ckpt", str(ckpt_path),
        "--profile-dir", str(profile_dir),
        "--num-workers", str(args.num_workers),
    ]
    env_note = f" env={cell.env}" if cell.env else ""
    print(f"[train] {cell.name} → {' '.join(cmd[2:])}{env_note}", flush=True)
    t0 = time.time()
    rc, tail = _run(cmd, log_path, env_extra=cell.env)
    duration = time.time() - t0

    rank_summaries = _read_rank_summaries(profile_dir)
    ok = rc == 0 and ckpt_path.exists()
    return {
        "cell": cell,
        "ok": ok,
        "rc": rc,
        "duration_s": round(duration, 1),
        "ckpt": str(ckpt_path) if ok else None,
        "rank_summaries": rank_summaries,
        "error": "" if ok else _classify_failure(tail),
        "tail": tail if not ok else "",
        "skipped": False,
    }


def run_infer_cell(ckpt: Path, stl_path: Path, mode: str, chunk_size: int | None,
                   results_dir: Path, vtp_dir: Path) -> tuple[int, str]:
    cmd = [
        "uv", "run", "main.py", "infer",
        "--ckpt", str(ckpt),
        "--stl", str(stl_path),
        "--out-dir", str(vtp_dir),
        "--profile-dir", str(results_dir),
    ]
    if mode == "cache":
        cmd += ["--use-cache"]
        if chunk_size is not None:
            cmd += ["--chunk-size", str(chunk_size)]
    log_path = results_dir / f"_runner_{stl_path.stem}_{mode}_{chunk_size or 'na'}.log"
    rc, tail = _run(cmd, log_path)
    return rc, tail


def _read_cell_row(cell_csv: Path) -> dict | None:
    """Return the first row of a per-cell results.csv, or None."""
    if not cell_csv.exists():
        return None
    try:
        with open(cell_csv, newline="") as f:
            data_rows = list(csv.DictReader(f))
        return data_rows[0] if data_rows else None
    except Exception:
        return None


def run_infer_for_ckpt(ckpt: Path, run_name: str, stl_samples: list[Path],
                        infer_root: Path, force: bool = False) -> dict:
    """Run all inference modes × samples for a given checkpoint.

    Each (stl, mode, chunk) gets its own subdirectory holding its own
    `results.csv` (single-row from `InferenceProfiler`). Cells with a prior
    `ok=1` row are skipped unless `force=True`; failed/missing cells are
    re-run. The aggregate `<run>/results.csv` is rewritten from scratch each
    invocation by collating per-cell rows.
    """
    base = infer_root / run_name
    if force and base.exists():
        # Wipe prior per-cell results so stale ok=1 rows can't shortcut us.
        shutil.rmtree(base)
    base.mkdir(parents=True, exist_ok=True)
    vtp_dir = base / "vtp"

    agg_path = base / "results.csv"
    agg_fields = ["stl", "mode", "chunk_size", "wall_s", "cuda_peak_mb",
                  "host_ram_peak_gb", "n_points", "ok", "error", "rc"]
    n_total = 0
    n_failed = 0
    n_skipped = 0
    with open(agg_path, "w", newline="") as agg_f:
        w = csv.DictWriter(agg_f, fieldnames=agg_fields)
        w.writeheader()
        for stl in stl_samples:
            for mode, cs in INFER_MODES:
                cell_dir = base / f"{stl.stem}__{mode}__{cs or 'na'}"
                cell_dir.mkdir(exist_ok=True)
                cell_csv = cell_dir / "results.csv"
                existing = _read_cell_row(cell_csv)
                row: dict = {f: "" for f in agg_fields}
                row.update({"stl": stl.name, "mode": mode,
                            "chunk_size": cs if cs is not None else ""})

                if not force and existing is not None and str(existing.get("ok")) == "1":
                    row.update({k: existing.get(k, "") for k in
                                ("wall_s", "cuda_peak_mb", "host_ram_peak_gb",
                                 "n_points", "ok", "error")})
                    row["rc"] = 0
                    w.writerow(row)
                    agg_f.flush()
                    n_total += 1
                    n_skipped += 1
                    print(f"[infer] {run_name} {stl.name} {mode} chunk={cs or '-'} "
                          f"SKIP (ok=1, peak={row['cuda_peak_mb']}MB)", flush=True)
                    continue

                rc, tail = run_infer_cell(ckpt, stl, mode, cs, cell_dir, vtp_dir)
                refreshed = _read_cell_row(cell_csv) or {}
                row.update({k: refreshed.get(k, "") for k in
                            ("wall_s", "cuda_peak_mb", "host_ram_peak_gb",
                             "n_points", "ok", "error")})
                row["rc"] = rc
                if rc != 0:
                    n_failed += 1
                    if not row.get("error"):
                        row["error"] = _classify_failure(tail)
                    row["ok"] = row.get("ok") or "0"
                w.writerow(row)
                agg_f.flush()
                n_total += 1
                print(f"[infer] {run_name} {stl.name} {mode} chunk={cs or '-'} "
                      f"rc={rc} peak={row.get('cuda_peak_mb', '?')}MB",
                      flush=True)

    return {"run_name": run_name, "n_total": n_total,
            "n_failed": n_failed, "n_skipped": n_skipped, "csv": agg_path}


# --------------------------------------------------------------------------- #
# Report                                                                      #
# --------------------------------------------------------------------------- #

def write_report(out_path: Path, train_results: list[dict],
                 infer_results: list[dict]) -> None:
    lines: list[str] = []
    lines.append("# Transolver-3 profiling report")
    lines.append("")
    lines.append(f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    # ---- Training table ----
    lines.append("## Training")
    lines.append("")
    lines.append("| run | layers | n_subsample | tile_size | status | epochs | wall (s) | "
                 "peak GPU mem (MB, max across ranks) | error |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in train_results:
        c = r["cell"]
        peaks = [s.get("peak_cuda_mb", 0.0) for s in r.get("rank_summaries", [])]
        peak_str = f"{max(peaks):.0f}" if peaks else "-"
        epochs = (r["rank_summaries"][0].get("epochs_completed", "-")
                  if r.get("rank_summaries") else "-")
        if r.get("rank_summaries"):
            wall_s = max(s.get("wall_s", 0) for s in r["rank_summaries"])
            wall_str = f"{wall_s:.1f}"
        else:
            wall_str = f"{r['duration_s']}"
        if r.get("skipped"):
            status = "♻️ cached"
        elif r["ok"]:
            status = "✅"
        else:
            status = "❌"
        lines.append(
            f"| {c.name} | {c.n_layers} | {c.n_subsample} | {c.tile_size} | "
            f"{status} | {epochs} | {wall_str} | "
            f"{peak_str} | {r['error'] or ''} |"
        )
    lines.append("")

    # Per-rank breakdown for any successful run.
    for r in train_results:
        if not r.get("rank_summaries"):
            continue
        lines.append(f"### {r['cell'].name} per-rank peaks")
        lines.append("")
        lines.append("| rank | peak GPU mem (MB) | wall (s) |")
        lines.append("|---|---|---|")
        for s in sorted(r["rank_summaries"], key=lambda x: x.get("rank", 0)):
            lines.append(
                f"| {s.get('rank', '-')} | {s.get('peak_cuda_mb', '-'):.0f} | "
                f"{s.get('wall_s', '-')} |"
            )
        lines.append("")

    # Failure tails
    for r in train_results:
        if r["ok"]:
            continue
        lines.append(f"### {r['cell'].name} failure tail")
        lines.append("")
        lines.append("```")
        lines.append(r.get("tail", ""))
        lines.append("```")
        lines.append("")

    # ---- Inference table ----
    lines.append("## Inference")
    lines.append("")
    n_skipped_total = sum(ir.get("n_skipped", 0) for ir in infer_results)
    n_total = sum(ir.get("n_total", 0) for ir in infer_results)
    n_failed_total = sum(ir.get("n_failed", 0) for ir in infer_results)
    lines.append(
        f"Per (run, stl, mode, chunk) cell. Total cells: {n_total} "
        f"({n_skipped_total} reused from prior runs, {n_failed_total} failures)."
    )
    lines.append("")
    lines.append("| run | stl | mode | chunk | n_points | ok | wall (s) | "
                 "GPU peak (MB) | host RAM peak (GB) | error |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for ir in infer_results:
        if not ir["csv"].exists():
            continue
        with open(ir["csv"], newline="") as f:
            for row in csv.DictReader(f):
                ok = row.get("ok", "")
                ok_mark = "✅" if str(ok) == "1" else "❌"
                lines.append(
                    f"| {ir['run_name']} | {row.get('stl', '')} | "
                    f"{row.get('mode', '')} | {row.get('chunk_size', '')} | "
                    f"{row.get('n_points', '')} | {ok_mark} | "
                    f"{row.get('wall_s', '')} | {row.get('cuda_peak_mb', '')} | "
                    f"{row.get('host_ram_peak_gb', '')} | {row.get('error', '')} |"
                )
        lines.append("")

    out_path.write_text("\n".join(lines))


# --------------------------------------------------------------------------- #
# Main                                                                        #
# --------------------------------------------------------------------------- #

def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--devices", type=int, default=4)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--out-dir", default="out/profile")
    p.add_argument("--n-infer-samples", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stl-dir", default="dataset/stl")
    p.add_argument("--skip-train", action="store_true")
    p.add_argument("--skip-infer", action="store_true")
    p.add_argument("--force", action="store_true",
                   help="Rerun every cell from scratch, ignoring cached ckpts and ok=1 rows.")
    p.add_argument("--idle-mem-mb", type=int, default=1000,
                   help="GPU memory threshold (MB) for --auto-idle. Raise if a fresh "
                        "GPU has small residual usage.")
    p.add_argument("--kill-orphans", action="store_true",
                   help="If pre-flight finds our own stale train workers, SIGTERM/SIGKILL "
                        "them automatically instead of aborting.")
    args = p.parse_args()

    # Pre-flight: refuse to start (or auto-clean) if previous workers are still
    # alive. Otherwise their VRAM holds make --auto-idle fail and the report
    # picks up stale rank summaries.
    orphans = _find_orphan_workers()
    if orphans:
        listing = ", ".join(f"PID {p.pid}" for p in orphans)
        if args.kill_orphans:
            print(f"[runner] killing {len(orphans)} stale train worker(s): {listing}",
                  flush=True)
            _kill_processes(orphans)
            time.sleep(2)
        else:
            print(f"[runner] ABORT: {len(orphans)} stale train worker(s) still running:",
                  flush=True)
            for p in orphans:
                try:
                    print(f"  PID {p.pid}: {' '.join(p.cmdline())}", flush=True)
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
            print("[runner] Pass --kill-orphans to terminate them automatically, "
                  "or kill manually before retrying.", flush=True)
            sys.exit(2)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out / "ckpt"
    ckpt_dir.mkdir(exist_ok=True)
    train_root = out / "train"
    infer_root = out / "infer"

    # ---- Train ----
    train_results: list[dict] = []
    if args.skip_train:
        # Reuse existing ckpts if present (load any prior rank summaries too).
        for cell in TRAIN_MATRIX:
            ck = ckpt_dir / f"{cell.name}.ckpt"
            pdir = train_root / cell.name
            train_results.append({
                "cell": cell,
                "ok": ck.exists(),
                "rc": 0 if ck.exists() else -3,
                "duration_s": 0.0,
                "ckpt": str(ck) if ck.exists() else None,
                "rank_summaries": _read_rank_summaries(pdir) if ck.exists() else [],
                "error": "" if ck.exists() else "no-ckpt-and-skipped",
                "tail": "",
                "skipped": ck.exists(),
            })
    else:
        for cell in TRAIN_MATRIX:
            ck = ckpt_dir / f"{cell.name}.ckpt"
            pdir = train_root / cell.name
            train_results.append(run_train(cell, args, ck, pdir))

    # ---- Sample STLs ----
    stl_dir = Path(args.stl_dir)
    all_stls = sorted(stl_dir.glob("*.stl"))
    if not all_stls:
        print(f"[runner] no STLs in {stl_dir} — skipping inference", flush=True)
        infer_results: list[dict] = []
    else:
        rng = random.Random(args.seed)
        n = min(args.n_infer_samples, len(all_stls))
        sample = rng.sample(all_stls, n)
        print(f"[runner] sampled {n} STLs: " +
              ", ".join(s.name for s in sample), flush=True)

        # ---- Infer ----
        infer_results = []
        if args.skip_infer:
            print("[runner] --skip-infer set, skipping", flush=True)
        else:
            for r in train_results:
                if not r["ok"]:
                    print(f"[infer] skipping {r['cell'].name}: training failed",
                          flush=True)
                    continue
                infer_results.append(
                    run_infer_for_ckpt(Path(r["ckpt"]), r["cell"].name,
                                        sample, infer_root, force=args.force)
                )

    write_report(out / "report.md", train_results, infer_results)
    print(f"[runner] report → {out / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
