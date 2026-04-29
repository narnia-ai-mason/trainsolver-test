"""Profiling helpers for Transolver-3 training and inference.

Two pieces:

- `SystemSampler`: a background-thread sampler that snapshots host RAM, CPU%,
  and per-GPU memory/utilization at fixed Hz and writes a CSV time-series.
  Backed by `psutil` for host metrics and `nvidia-smi` (subprocess) for GPUs.
- `InferenceProfiler`: a context manager that records per-call wall time and
  CUDA peak memory to a CSV. Used to sweep inference modes (cache on/off,
  chunk size) per STL.

Designed so the orchestrator script can collect these artifacts unattended
and aggregate them into a final report.
"""

from __future__ import annotations

import csv
import os
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from threading import Event, Thread

import psutil


# --------------------------------------------------------------------------- #
# CUDA peak helpers                                                           #
# --------------------------------------------------------------------------- #

def cuda_peak_mb(device: int | None = None) -> float:
    import torch
    if not torch.cuda.is_available():
        return 0.0
    return torch.cuda.max_memory_allocated(device) / (1024 ** 2)


def reset_cuda_peak(device: int | None = None) -> None:
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


# --------------------------------------------------------------------------- #
# System sampler                                                              #
# --------------------------------------------------------------------------- #

_NVML_INITED = False


def _ensure_nvml() -> bool:
    """Initialize NVML once. Return True iff usable.

    pynvml is preferred over `nvidia-smi` because the subprocess spawn pays a
    huge cost from a process with many open FDs (DataLoader workers, CUDA
    streams) — Python's default `close_fds=True` walks every FD in the child.
    A direct NVML call has no such overhead.
    """
    global _NVML_INITED
    if _NVML_INITED:
        return True
    try:
        import pynvml  # noqa: F401  (provided by nvidia-ml-py)
        pynvml.nvmlInit()
        _NVML_INITED = True
        return True
    except Exception:
        return False


def _query_gpus() -> list[tuple[int, int, int]]:
    """Return [(physical_index, mem_used_mb, util_pct)].

    Honors `CUDA_VISIBLE_DEVICES`. Empty list if neither pynvml nor
    nvidia-smi is usable.
    """
    rows: list[tuple[int, int, int]] = []
    if _ensure_nvml():
        import pynvml
        try:
            n = pynvml.nvmlDeviceGetCount()
            for i in range(n):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                mem = pynvml.nvmlDeviceGetMemoryInfo(h)
                util = pynvml.nvmlDeviceGetUtilizationRates(h)
                rows.append((i, int(mem.used // (1024 ** 2)), int(util.gpu)))
        except Exception:
            rows = []
    if not rows:
        # Fallback: nvidia-smi. Slow under heavy fork pressure but works
        # without nvidia-ml-py.
        try:
            out = subprocess.check_output(
                ["nvidia-smi",
                 "--query-gpu=index,memory.used,utilization.gpu",
                 "--format=csv,noheader,nounits"],
                text=True, timeout=2.0,
            )
            for line in out.strip().splitlines():
                idx, mem, util = (int(x.strip()) for x in line.split(","))
                rows.append((idx, mem, util))
        except (FileNotFoundError, subprocess.SubprocessError):
            return []

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        keep = {int(x) for x in visible.split(",") if x.strip().isdigit()}
        rows = [r for r in rows if r[0] in keep]
    return rows


class SystemSampler:
    """Background thread that writes a CSV time-series of host + GPU usage.

    Columns: t_s, host_ram_gb, cpu_pct, gpu{i}_mem_mb, gpu{i}_util_pct ...
    """

    def __init__(self, csv_path: str | Path, period_s: float = 1.0):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self.period_s = period_s
        self._stop = Event()
        self._thread: Thread | None = None
        self._t0: float | None = None
        self._gpu_indices: list[int] = []

    def start(self) -> None:
        # Prime psutil so the next cpu_percent call returns a real delta.
        psutil.cpu_percent(interval=None)
        self._gpu_indices = [r[0] for r in _query_gpus()]
        self._t0 = time.time()
        self._stop.clear()
        self._thread = Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.period_s + 1.0)
            self._thread = None

    def _run(self) -> None:
        import traceback
        cols = ["t_s", "host_ram_gb", "cpu_pct"]
        for i in self._gpu_indices:
            cols += [f"gpu{i}_mem_mb", f"gpu{i}_util_pct"]
        err_log = self.csv_path.with_suffix(".err")

        def _err(msg: str) -> None:
            try:
                with open(err_log, "a") as ef:
                    ef.write(f"[{time.time() - (self._t0 or 0):.2f}] {msg}\n")
            except Exception:
                pass

        f = None
        sample_n = 0
        try:
            f = open(self.csv_path, "w", newline="")
            w = csv.writer(f)
            w.writerow(cols)
            f.flush()
            while not self._stop.is_set():
                try:
                    row = self._sample()
                    w.writerow(row)
                    f.flush()
                    sample_n += 1
                except BaseException as e:
                    _err(f"[sample {sample_n}] {type(e).__name__}: {e}\n"
                         + traceback.format_exc())
                self._stop.wait(self.period_s)
        except BaseException as e:
            _err(f"[fatal after {sample_n} samples] {type(e).__name__}: {e}\n"
                 + traceback.format_exc())
        finally:
            if f is not None:
                try:
                    f.close()
                except Exception:
                    pass

    def _sample(self) -> list:
        assert self._t0 is not None
        t = time.time() - self._t0
        ram_gb = psutil.virtual_memory().used / (1024 ** 3)
        cpu = psutil.cpu_percent(interval=None)
        row: list = [f"{t:.2f}", f"{ram_gb:.2f}", f"{cpu:.1f}"]
        gpus = {idx: (mem, util) for idx, mem, util in _query_gpus()}
        for i in self._gpu_indices:
            mem, util = gpus.get(i, (0, 0))
            row += [mem, util]
        return row


# --------------------------------------------------------------------------- #
# Inference profiler                                                          #
# --------------------------------------------------------------------------- #

class InferenceProfiler:
    """Per-call wall time + CUDA peak memory + host RAM peak, dumped to CSV.

    Usage:
        with InferenceProfiler("results.csv") as prof:
            for stl in stls:
                with prof.measure(stl=stl.name, mode="forward"):
                    predict_stl_to_vtp(...)
    """

    FIELDS = (
        "stl",
        "mode",
        "chunk_size",
        "wall_s",
        "cuda_peak_mb",
        "host_ram_peak_gb",
        "n_points",
        "ok",
        "error",
    )

    def __init__(self, csv_path: str | Path):
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.csv_path, "w", newline="")
        self._writer = csv.DictWriter(self._fh, fieldnames=self.FIELDS)
        self._writer.writeheader()
        self._fh.flush()

    def __enter__(self) -> "InferenceProfiler":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    @contextmanager
    def measure(self, **meta):
        """Record one inference. Pass any of FIELDS via kwargs.

        On exception, records `ok=0` with the exception's class name as `error`,
        then re-raises so the caller can decide whether to abort.
        """
        import torch

        reset_cuda_peak()
        ram_before = psutil.virtual_memory().used / (1024 ** 3)
        ram_peak = ram_before
        t0 = time.time()
        record: dict = {k: meta.get(k, "") for k in self.FIELDS}

        # Sample host RAM during the call from a tiny watcher thread.
        stop = Event()

        def watch():
            nonlocal ram_peak
            while not stop.is_set():
                ram_peak = max(ram_peak, psutil.virtual_memory().used / (1024 ** 3))
                stop.wait(0.1)

        watcher = Thread(target=watch, daemon=True)
        watcher.start()

        try:
            yield record
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            record["ok"] = 1
        except BaseException as e:
            record["ok"] = 0
            record["error"] = type(e).__name__
            raise
        finally:
            stop.set()
            watcher.join(timeout=0.5)
            record["wall_s"] = round(time.time() - t0, 4)
            record["cuda_peak_mb"] = round(cuda_peak_mb(), 1)
            record["host_ram_peak_gb"] = round(ram_peak, 2)
            # Fill any unset string fields with "".
            for k in self.FIELDS:
                record.setdefault(k, "")
            self._writer.writerow(record)
            self._fh.flush()
