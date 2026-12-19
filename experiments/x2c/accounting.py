"""Full host-memory ledger and paired statistics for X2C qualification.

The ledger is deliberately explicit about memory that a KV cache can "free"
into: resident KV per tier, retained staging capacity, transient staging peak,
metadata/index/page-table bytes, compression scratch (reserved), cold-file
bytes (SSD-resident, not host RAM), page cache attributable to DDM cold files,
process RSS/PSS peaks and allocator slack.  The MR denominator is stated in
:func:`memory_reduction` and is always T0's full host footprint at the same
trace position.

Page cache attribution is measured per cold file with ``mincore(2)``: a page
that is resident in the file mapping is attributable to DDM.  The
``X2C-IO-COLD`` path requests ``POSIX_FADV_DONTNEED`` after every write *and*
read, so its attributable page cache is expected to be ~0; the ledger records
the measured value rather than assuming it.  A system-wide ``/proc/meminfo``
Cached delta is recorded as an informational cross-check only (it is noisy on
a shared box).
"""
from __future__ import annotations

import ctypes
import json
import math
import mmap
import os
import sys
import threading
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ``torch`` is only needed for the bootstrap helper; accounting itself is
# torch-free so the ledger tests can run without the heavy runtime.
def _bootstrap_median_ci(values: Sequence[float], samples: int = 10_000, seed: int = 0) -> Dict[str, float]:
    """Percentile bootstrap 95% CI of the median (torch-free, deterministic)."""
    if not values:
        return {"point": float("nan"), "ci95_lower": float("nan"), "ci95_upper": float("nan"), "bootstrap_samples": 0}
    import random

    rng = random.Random(seed)
    data = sorted(float(v) for v in values)
    n = len(data)
    meds: List[float] = []
    for _ in range(samples):
        draw = sorted(data[rng.randrange(n)] for _ in range(n))
        meds.append(0.5 * (draw[(n - 1) // 2] + draw[n // 2]))
    meds.sort()
    lo = meds[int(0.025 * (samples - 1))]
    hi = meds[int(0.975 * (samples - 1))]
    point = 0.5 * (data[(n - 1) // 2] + data[n // 2])
    return {"point": point, "ci95_lower": lo, "ci95_upper": hi, "bootstrap_samples": samples}


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank-ish percentile matching ``tools/ddm_experiment`` style."""
    if not values:
        return float("nan")
    s = sorted(values)
    return s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))]


def summary(values: Sequence[float]) -> Dict[str, float]:
    if not values:
        return {"n": 0, "mean": float("nan"), "p50": float("nan"), "p95": float("nan"), "p99": float("nan"), "min": float("nan"), "max": float("nan")}
    s = sorted(values)
    return {
        "n": len(s),
        "mean": sum(s) / len(s),
        "p50": percentile(s, 0.50),
        "p95": percentile(s, 0.95),
        "p99": percentile(s, 0.99),
        "min": s[0],
        "max": s[-1],
    }


def paired_ratio(arm: Sequence[float], base: Sequence[float], samples: int = 10_000) -> Dict[str, Any]:
    """Paired per-repeat ratios ``arm/base`` + bootstrap CI of their median."""
    if len(arm) != len(base):
        raise ValueError("paired samples must have equal length")
    ratios = [a / b for a, b in zip(arm, base) if b > 0]
    return {
        "pair_count": len(ratios),
        "per_repeat_ratio": [round(r, 6) for r in ratios],
        "median_ratio": _bootstrap_median_ci(ratios, samples=samples),
    }


# ---------------------------------------------------------------------------
# Process memory (psutil is optional; /proc is the source of truth)
# ---------------------------------------------------------------------------
def _proc_status() -> Dict[str, int]:
    out: Dict[str, int] = {}
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith(("VmRSS:", "RssAnon:", "RssFile:", "RssShmem:", "VmHWM:", "VmSize:")):
                    key, val = line.split(":", 1)
                    out[key] = int(val.strip().split()[0]) * 1024
    except OSError:
        pass
    return out


def _pss_bytes() -> Optional[int]:
    try:
        with open("/proc/self/smaps_rollup", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("Pss:"):
                    return int(line.split(":", 1)[1].strip().split()[0]) * 1024
    except OSError:
        return None
    return None


def process_memory() -> Dict[str, Optional[int]]:
    """Current RSS/PSS and the kernel's high-water mark for this process."""
    st = _proc_status()
    return {
        "rss_bytes": st.get("VmRSS"),
        "rss_peak_bytes": st.get("VmHWM"),
        "rss_anon_bytes": st.get("RssAnon"),
        "rss_file_bytes": st.get("RssFile"),
        "rss_shmem_bytes": st.get("RssShmem"),
        "pss_bytes": _pss_bytes(),
    }


class RSSSampler:
    """Background peak-RSS/PSS sampler (psutil-equivalent, torch-free)."""

    def __init__(self, interval_s: float = 0.002) -> None:
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples = 0
        self.peak_rss = 0
        self.peak_pss = 0

    def _loop(self) -> None:
        while not self._stop.is_set():
            pm = process_memory()
            if pm["rss_bytes"]:
                self.peak_rss = max(self.peak_rss, int(pm["rss_bytes"]))
            if pm["pss_bytes"]:
                self.peak_pss = max(self.peak_pss, int(pm["pss_bytes"]))
            self.samples += 1
            self._stop.wait(self.interval_s)

    def __enter__(self) -> "RSSSampler":
        pm = process_memory()
        self.peak_rss = int(pm["rss_bytes"] or 0)
        self.peak_pss = int(pm["pss_bytes"] or 0)
        self._thread = threading.Thread(target=self._loop, name="x2c-rss-sampler", daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        pm = process_memory()
        if pm["rss_bytes"]:
            self.peak_rss = max(self.peak_rss, int(pm["rss_bytes"]))
        if pm["pss_bytes"]:
            self.peak_pss = max(self.peak_pss, int(pm["pss_bytes"]))


# ---------------------------------------------------------------------------
# Attributable page cache (mincore) and O_DIRECT probe
# ---------------------------------------------------------------------------
def _libc() -> Any:
    return ctypes.CDLL(None, use_errno=True)


def resident_file_pages(path: str) -> Tuple[int, int]:
    """Return ``(resident_bytes, total_bytes)`` for ``path`` via mincore.

    Only pages of this specific file are counted, so the result is the page
    cache *attributable to DDM* rather than a noisy system-wide delta.
    """
    try:
        size = os.path.getsize(path)
    except OSError:
        return 0, 0
    if size <= 0:
        return 0, 0
    page = os.sysconf("SC_PAGE_SIZE")
    n_pages = (size + page - 1) // page
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return 0, size
    try:
        try:
            mm = mmap.mmap(fd, size, access=mmap.ACCESS_COPY)
        except (OSError, ValueError):
            return 0, size
        try:
            buf = (ctypes.c_ubyte * n_pages)()
            addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
            libc = _libc()
            libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
            libc.mincore.restype = ctypes.c_int
            rc = libc.mincore(ctypes.c_void_p(addr), ctypes.c_size_t(size), buf)
            if rc != 0:
                return 0, size
            resident = sum(1 for i in range(n_pages) if buf[i] & 1) * page
            return min(resident, size), size
        finally:
            mm.close()
    finally:
        os.close(fd)


def fadvise_dontneed(fd: int, offset: int = 0, length: int = 0) -> bool:
    if not (hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")):
        return False
    try:
        os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        return True
    except OSError:
        return False


def probe_o_direct(directory: str) -> Dict[str, Any]:
    """Probe O_DIRECT on the cold-store filesystem; record support or failure."""
    result: Dict[str, Any] = {"supported": False, "error": None, "aligned_bytes": 4096}
    if not hasattr(os, "O_DIRECT"):
        result["error"] = "os.O_DIRECT not available"
        return result
    path = os.path.join(directory, f"x2c-odirect-probe-{os.getpid()}.bin")
    fd = -1
    try:
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_DIRECT, 0o600)
        mm = mmap.mmap(-1, 4096)
        mm.write(b"\x00" * 4096)
        mm.seek(0)
        written = os.write(fd, mm)
        result["supported"] = written == 4096
        if written != 4096:
            result["error"] = f"short write {written}"
    except OSError as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.unlink(path)
        except OSError:
            pass
    return result


# ---------------------------------------------------------------------------
# Metadata / allocator-slack estimation
# ---------------------------------------------------------------------------
def deep_sizeof(obj: Any, seen: Optional[set] = None, depth: int = 0, max_depth: int = 6) -> int:
    """Approximate retained Python-heap bytes for DDM metadata structures.

    Used for metadata/index/page-table accounting (ledger events, session
    tables, block tables).  It is an estimate, labeled as such; the RSS-based
    allocator-slack line keeps the ledger honest about what it misses.
    """
    if seen is None:
        seen = set()
    if id(obj) in seen or depth > max_depth:
        return 0
    seen.add(id(obj))
    total = sys.getsizeof(obj)
    if isinstance(obj, dict):
        for k, v in obj.items():
            total += deep_sizeof(k, seen, depth + 1, max_depth)
            total += deep_sizeof(v, seen, depth + 1, max_depth)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for v in obj:
            total += deep_sizeof(v, seen, depth + 1, max_depth)
    return total


class MemoryLedger:
    """One arm's full host-memory ledger at one trace position.

    ``host_footprint_bytes`` is the MR numerator: resident KV (all tiers) +
    retained staging + metadata + attributable page cache + allocator slack.
    Cold-file bytes are on the SSD and are reported separately (never counted
    as host RAM, never counted as a saving).
    """

    def __init__(self, arm: str) -> None:
        self.arm = arm
        self.resident_kv_hot_bytes = 0
        self.resident_kv_warm_bytes = 0
        self.resident_kv_cold_bytes = 0
        self.staging_capacity_bytes = 0
        self.staging_transient_peak_bytes = 0
        self.metadata_bytes = 0
        self.compression_scratch_bytes = 0
        self.cold_file_bytes = 0
        self.page_cache_attributable_bytes = 0
        self.page_cache_file_bytes = 0
        self.allocator_slack_bytes = 0
        self.rss_bytes: Optional[int] = None
        self.pss_bytes: Optional[int] = None
        self.rss_peak_bytes = 0
        self.pss_peak_bytes = 0
        self.gpu_resident_bytes = 0  # no GPU on this box
        self.copies: Dict[str, int] = {"copies": 0, "copy_bytes": 0, "avoided_copies": 0, "avoided_copy_bytes": 0}
        self.io: Dict[str, Any] = {}
        self.extra: Dict[str, Any] = {}
        self.honesty_ok = True
        self.honesty_note = ""

    @property
    def resident_kv_bytes(self) -> int:
        return self.resident_kv_hot_bytes + self.resident_kv_warm_bytes + self.resident_kv_cold_bytes

    @property
    def accounted_bytes(self) -> int:
        return (
            self.resident_kv_bytes
            + self.staging_capacity_bytes
            + self.metadata_bytes
            + self.compression_scratch_bytes
            + self.page_cache_attributable_bytes
        )

    @property
    def host_footprint_bytes(self) -> int:
        return self.accounted_bytes + self.allocator_slack_bytes

    def finalize_slack(self, baseline_rss_bytes: int, threshold_bytes: int) -> None:
        """Reconcile measured RSS delta with accounted DDM bytes.

        ``allocator_slack = max(0, (RSS - baseline) - accounted)``.  A large
        *negative* residual (accounted > RSS delta) is normal for shared /
        cold-file pages; a positive residual above ``threshold_bytes`` means
        memory was freed into an uncounted place and the MR is not honest.
        """
        self.rss_bytes = process_memory().get("rss_bytes")
        self.pss_bytes = process_memory().get("pss_bytes")
        measured = max(0, int(self.rss_bytes or 0) - int(baseline_rss_bytes))
        residual = measured - self.accounted_bytes
        self.allocator_slack_bytes = max(0, residual)
        self.extra["rss_delta_bytes"] = measured
        self.extra["residual_unaccounted_bytes"] = residual
        self.honesty_ok = residual <= threshold_bytes
        self.honesty_note = (
            f"residual {residual} B vs threshold {threshold_bytes} B"
            if self.honesty_ok
            else f"UNACCOUNTED RSS delta {residual} B exceeds {threshold_bytes} B"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arm": self.arm,
            "resident_kv_hot_bytes": self.resident_kv_hot_bytes,
            "resident_kv_warm_bytes": self.resident_kv_warm_bytes,
            "resident_kv_cold_bytes": self.resident_kv_cold_bytes,
            "resident_kv_total_bytes": self.resident_kv_bytes,
            "staging_capacity_bytes": self.staging_capacity_bytes,
            "staging_transient_peak_bytes": self.staging_transient_peak_bytes,
            "metadata_bytes": self.metadata_bytes,
            "compression_scratch_bytes": self.compression_scratch_bytes,
            "cold_file_bytes_on_ssd": self.cold_file_bytes,
            "page_cache_attributable_bytes": self.page_cache_attributable_bytes,
            "page_cache_file_bytes": self.page_cache_file_bytes,
            "allocator_slack_bytes": self.allocator_slack_bytes,
            "rss_bytes": self.rss_bytes,
            "pss_bytes": self.pss_bytes,
            "rss_peak_bytes": self.rss_peak_bytes,
            "pss_peak_bytes": self.pss_peak_bytes,
            "gpu_resident_bytes": self.gpu_resident_bytes,
            "accounted_bytes": self.accounted_bytes,
            "host_footprint_bytes": self.host_footprint_bytes,
            "copies": dict(self.copies),
            "io": dict(self.io),
            "extra": dict(self.extra),
            "honesty_ok": self.honesty_ok,
            "honesty_note": self.honesty_note,
        }


def memory_reduction(arm_footprint: int, t0_footprint: int) -> Dict[str, Any]:
    """MR = 1 - arm/T0 at the same trace position; denominator stated."""
    mr = 1.0 - (arm_footprint / t0_footprint) if t0_footprint > 0 else float("nan")
    return {
        "mr": mr,
        "mr_pct": round(mr * 100.0, 4),
        "denominator": "T0 full host footprint at the same trace position (bytes)",
        "t0_host_footprint_bytes": int(t0_footprint),
        "arm_host_footprint_bytes": int(arm_footprint),
    }


def atomic_write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, sort_keys=False)
        fh.write("\n")
    os.replace(tmp, path)


def atomic_write_text(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)
