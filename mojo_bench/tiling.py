"""Plan cache tiles once, before packing or timing a matrix."""

import mmap
import os
import subprocess
import sys
from functools import lru_cache
from math import sqrt
from pathlib import Path
from typing import NamedTuple

from .paper.planner import paper_tiles

PLANNERS = ("paper", "contiguous")


class Cache(NamedTuple):
    l2: int
    l3: int
    page_size: int = mmap.PAGESIZE


def _total_l3():
    # The reference asks lscpu for the combined L3 capacity on all sockets.
    # Deduplicate the per-CPU sysfs entries by their set of sharing CPUs.
    caches = {}
    for entry in Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cache/index*"):
        if (entry / "level").read_text().strip() == "3":
            shared = (entry / "shared_cpu_list").read_text().strip()
            if shared not in caches:
                caches[shared] = _cache_bytes(entry)
    return sum(caches.values())


def _cache_bytes(entry):
    size = (entry / "size").read_text().strip().upper()
    scale = {"K": 1024, "M": 1024**2, "G": 1024**3}.get(size[-1], 1)
    return int(size.rstrip("KMG")) * scale


@lru_cache(maxsize=2)
def host_cache(planner="contiguous"):
    """Return the cache and page budgets used by the requested planner."""
    if planner == "paper":
        local = host_cache()
        total = 0
        if sys.platform == "linux":
            try:
                total = _total_l3()
            except (OSError, ValueError):
                pass
        return Cache(local.l2, total or local.l3, 4096)
    if planner != "contiguous":
        raise ValueError(f"unknown planner {planner!r}")
    fallback = Cache(512 * 1024, 8 * 1024**2)
    try:
        if sys.platform == "linux":
            cpu = min(os.sched_getaffinity(0))
            root = Path(f"/sys/devices/system/cpu/cpu{cpu}/cache")
            sizes = {}
            for entry in root.glob("index*"):
                level = int((entry / "level").read_text())
                if level in (2, 3):
                    sizes[level] = _cache_bytes(entry)
            if 2 in sizes:
                return Cache(sizes[2], sizes.get(3, sizes[2]))
        elif sys.platform == "darwin":

            def sysctl(key):
                p = subprocess.run(["sysctl", "-n", key], capture_output=True)
                return int(p.stdout) if p.returncode == 0 else 0

            # Apple Silicon shares L2 within a cluster, with no reported L3.
            shared = sysctl("hw.perflevel0.l2cachesize")
            if shared:
                cores = sysctl("hw.perflevel0.cpusperl2") or 1
                return Cache(shared // cores, shared)
            l2 = sysctl("hw.l2cachesize") or fallback.l2
            return Cache(l2, sysctl("hw.l3cachesize") or l2)
    except (OSError, ValueError):
        pass
    return fallback


class Tiles(NamedTuple):
    m_tile: int
    k_tile: int
    n_tile: int


def choose_tiles(
    m,
    k,
    n,
    nnz,
    threads,
    mr,
    nr,
    *,
    planner="contiguous",
    cache=None,
    sparse_a=True,
    tlb_entries=0,
    m_tile=None,
    k_tile=None,
    n_tile=None,
    itemsize=4,
):
    """CAKE-style sizing. Nr is the register width in scalar elements."""
    if planner not in PLANNERS:
        raise ValueError(f"unknown planner {planner!r}")
    cache = cache or host_cache(planner)
    if min(m, k, n, threads, mr, nr, itemsize, *cache) <= 0 or not 0 <= nnz <= m * k:
        raise ValueError("invalid matrix, worker count or cache dimensions")
    if tlb_entries < 0 or any(
        x is not None and not 0 <= x < 2**32 for x in (m_tile, k_tile, n_tile)
    ):
        raise ValueError("invalid TLB budget or tile sizes")

    if planner == "paper":
        if itemsize not in (4, 8):
            raise ValueError("the paper planner supports float32 and float64")
        mc, kc, nc = paper_tiles(
            m, k, n, nnz, threads, mr, nr, cache, sparse_a, tlb_entries, itemsize
        )
        if m_tile is not None:
            # A zero override asks for one panel-aligned range per worker.
            height = m_tile or (m + threads - 1) // threads
            mc = (height + mr - 1) // mr * mr
        if k_tile is not None:
            kc = min(k_tile or k, k)
        if n_tile is not None:
            nc = min(n_tile or n, n)
        return Tiles(mc, kc, nc)

    # Reserve half of each cache, as in get_cache_dims_4. Sparse A needs
    # roughly three words per nonzero for values, indices and metadata.
    workers = min(threads, (m + mr - 1) // mr)
    density = nnz / (m * k)
    weight = 3 * max(0.001, density) if sparse_a else 1
    l2 = cache.l2 // (2 * itemsize)
    l3 = cache.l3 // (2 * itemsize)

    # Shared footprint for p workers, assuming Nc ~ p*Mc and Kc ~ Mc.
    mc = int(sqrt(l3 / (workers * (weight + 1 + workers))))
    per_worker = (m + workers - 1) // workers
    mc = min(max(mr, mc // mr * mr), per_worker) if m_tile is None else m_tile
    mc = (mc + mr - 1) // mr * mr
    rows = min(mc or per_worker, per_worker)
    nc = max(nr, workers * rows // nr * nr) if n_tile is None else n_tile or n

    # Each nonzero selects at most one B row. Estimate active B rows from
    # the mean nnz per M tile, reserving space for the C register columns.
    if k_tile is None:
        width = min(n, nc, nr)
        # For oversized manual M tiles, model the portion resident in L2.
        resident = min(rows, max(mr, l2 // (2 * width)))
        active = min(1, density * resident) if sparse_a else 1
        cost_per_k = weight * resident + active * width
        kc = max(1, int((l2 - resident * width) / cost_per_k))
        # Narrow N tiles do not change the page stride between B rows.
        if tlb_entries:
            kc = min(kc, max(1, tlb_entries * cache.page_size // (n * itemsize)))
    else:
        kc = k_tile or k
    return Tiles(mc, min(k, kc), min(n, nc))
