"""Per-process performance caps (threads, DuckDB memory) and hardware facts.

Many agent processes share one machine, so every process gets *modest*
pools instead of "use the whole box":

  - ``apply_thread_env()`` bounds BLAS/OpenMP/numba/polars thread pools.
    Call it at each entrypoint before numpy/polars/numba are imported (the
    MCP server and CLI do); if they are already loaded it also applies the
    cap at runtime where the library allows it.
  - ``tune_duckdb_connection()`` sets DuckDB ``threads`` / ``memory_limit``.

Settings come from ``config.yaml`` ``performance:`` and can be overridden
per process with environment variables:

  ===================  ================================  =========
  config key           env override                      default
  ===================  ================================  =========
  threads              ALPHA_ENGINE_THREADS              4
  duckdb_threads       ALPHA_ENGINE_DUCKDB_THREADS       = threads
  duckdb_memory_limit  ALPHA_ENGINE_DUCKDB_MEMORY_LIMIT  1.5GB
  ===================  ================================  =========

Nothing here touches the GPU: probing CUDA creates a context (~300 MB RSS,
~200 MiB VRAM per process), so ``gpu_available()`` is only called when a
caller explicitly asks for a CUDA code path (``run_sweep(use_gpu=True)``).
"""
from __future__ import annotations

import os
import re
import sys
from functools import lru_cache

DEFAULT_THREADS = 4
DEFAULT_DUCKDB_MEMORY = "1.5GB"

ENV_THREADS = "ALPHA_ENGINE_THREADS"
ENV_DUCKDB_THREADS = "ALPHA_ENGINE_DUCKDB_THREADS"
ENV_DUCKDB_MEMORY = "ALPHA_ENGINE_DUCKDB_MEMORY_LIMIT"

_MEM_RE = re.compile(r"^[0-9]+(\.[0-9]+)?[KMGT]i?B$", re.IGNORECASE)

_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
                "NUMEXPR_MAX_THREADS", "NUMBA_NUM_THREADS",
                "POLARS_MAX_THREADS", "RAYON_NUM_THREADS")


def _read(path: str) -> str:
    with open(path) as f:
        return f.read().strip()


def _pos_int(v) -> int | None:
    try:
        n = int(str(v).strip())
    except (TypeError, ValueError):
        return None
    return n if n >= 1 else None


@lru_cache(maxsize=1)
def _config_performance() -> dict:
    try:
        from .config import load_config
        return dict((load_config() or {}).get("performance") or {})
    except Exception:  # noqa: BLE001 - missing/invalid config -> defaults
        return {}


def performance_settings(cfg: dict | None = None) -> dict:
    """Resolved per-process caps: {threads, duckdb_threads, duckdb_memory_limit}.

    Precedence: env override > ``cfg['performance']`` (or config.yaml when
    cfg is None) > defaults."""
    perf = dict((cfg or {}).get("performance") or {}) if cfg is not None \
        else _config_performance()
    threads = (_pos_int(os.environ.get(ENV_THREADS))
               or _pos_int(perf.get("threads")) or DEFAULT_THREADS)
    duck_threads = (_pos_int(os.environ.get(ENV_DUCKDB_THREADS))
                    or _pos_int(perf.get("duckdb_threads")) or threads)
    mem = (os.environ.get(ENV_DUCKDB_MEMORY, "").strip()
           or str(perf.get("duckdb_memory_limit") or "").strip()
           or DEFAULT_DUCKDB_MEMORY).replace(" ", "")
    if not _MEM_RE.match(mem):
        mem = DEFAULT_DUCKDB_MEMORY
    return {"threads": int(threads), "duckdb_threads": int(duck_threads),
            "duckdb_memory_limit": mem}


def _physical_cores() -> int:
    """Distinct (package, core) pairs from sysfs; falls back to logical."""
    logical = os.cpu_count() or 1
    try:
        base = "/sys/devices/system/cpu"
        cores = set()
        for name in os.listdir(base):
            if not (name.startswith("cpu") and name[3:].isdigit()):
                continue
            topo = f"{base}/{name}/topology"
            try:
                cores.add((_read(f"{topo}/physical_package_id"),
                           _read(f"{topo}/core_id")))
            except OSError:
                continue
        return max(1, len(cores)) if cores else logical
    except OSError:
        return logical


def _total_ram_gb() -> float:
    try:
        return int(_read("/proc/meminfo").split("MemTotal:")[1]
                   .split("kB")[0]) / 1e6
    except Exception:
        return 8.0


def _available_ram_gb() -> float:
    try:
        info = _read("/proc/meminfo")
        avail = int(info.split("MemAvailable:")[1].split("kB")[0]) / 1e6
        return min(avail, _total_ram_gb())
    except Exception:
        return 4.0


def _mem_gb(limit: str) -> float:
    s = limit.strip().upper().replace("IB", "B")
    for unit, mult in (("TB", 1e3), ("GB", 1.0), ("MB", 1e-3), ("KB", 1e-6)):
        if s.endswith(unit):
            try:
                return float(s[:-len(unit)]) * mult
            except ValueError:
                break
    return 1.5


@lru_cache(maxsize=1)
def hardware_profile() -> dict:
    """Machine facts + this process's caps. Never probes the GPU."""
    caps = performance_settings()
    prof: dict = {"cpu_cores_logical": os.cpu_count() or 4,
                  "cpu_cores_physical": _physical_cores(),
                  "ram_total_gb": round(_total_ram_gb(), 2),
                  "ram_available_gb": round(_available_ram_gb(), 2),
                  "recommended_threads": caps["threads"],
                  "duckdb_threads": caps["duckdb_threads"],
                  "duckdb_memory_limit": caps["duckdb_memory_limit"],
                  "duckdb_memory_gb": _mem_gb(caps["duckdb_memory_limit"])}
    return prof


def gpu_profile() -> dict:
    """GPU facts. Creates a CUDA context: call only on explicit GPU requests."""
    ok = gpu_available()
    return {"gpu": ok, "gpu_name": _gpu_name() if ok else None}


def _gpu_name() -> str | None:
    try:
        from numba import cuda
        name = cuda.get_current_device().name
        return str(name.decode()) if isinstance(name, bytes) else str(name)
    except Exception:
        return None


@lru_cache(maxsize=1)
def gpu_available() -> bool:
    """True when numba.cuda can address a device. Creates a CUDA context."""
    try:
        from numba import cuda  # noqa: PLC0415
        if not cuda.is_available():
            return False
        cuda.get_current_device()
        return True
    except Exception:
        return False


def apply_thread_env(force: bool = False, threads: int | None = None) -> dict:
    """Bound BLAS/OpenMP/numba/polars pools for this process.

    Sets the thread env vars (pre-set values win unless force=True) so
    libraries imported later start with small pools; when numpy/numba are
    already imported, also applies the cap at runtime (threadpoolctl /
    numba.set_num_threads), best-effort. Returns the env vars it set."""
    n = _pos_int(threads) or performance_settings()["threads"]
    applied = {}
    numba_loaded = "numba" in sys.modules
    for k in _THREAD_VARS:
        if k == "NUMBA_NUM_THREADS" and numba_loaded:
            # numba re-reads this variable on every compile and refuses a
            # value different from its launched pool; once it is imported
            # only the runtime cap below is safe.
            continue
        if force or k not in os.environ:
            os.environ[k] = str(n)
            applied[k] = str(n)
    cache_dir = os.environ.get("ALPHA_ENGINE_NUMBA_CACHE")
    if cache_dir:
        os.environ.setdefault("NUMBA_CACHE_DIR", cache_dir)
    if "numpy" in sys.modules:
        try:
            from threadpoolctl import threadpool_limits
            threadpool_limits(n)
        except Exception:  # noqa: BLE001 - optional runtime cap
            pass
    if numba_loaded:
        try:
            import numba
            numba.set_num_threads(min(n, numba.config.NUMBA_NUM_THREADS))
        except Exception:  # noqa: BLE001
            pass
    return applied


def tune_duckdb_connection(con, cfg: dict | None = None) -> None:
    """Apply this process's DuckDB caps (threads, memory_limit)."""
    caps = performance_settings(cfg)
    try:
        con.execute(f"SET memory_limit='{caps['duckdb_memory_limit']}'")
        con.execute(f"SET threads={int(caps['duckdb_threads'])}")
        con.execute("SET preserve_insertion_order=false")  # lower peak memory
        con.execute("SET enable_progress_bar=false")
    except Exception:
        pass  # older duckdb or restricted connection -- defaults are fine


def float32_matrix(df):
    """Halve memory of a large price/return panel (precision-safe here)."""
    import numpy as np

    cols_num = df.select_dtypes(include=[np.floating]).columns
    out = df.copy()
    out[cols_num] = out[cols_num].astype(np.float32)
    return out
