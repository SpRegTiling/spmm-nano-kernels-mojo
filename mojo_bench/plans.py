"""Turn the paper method tables or explicit mappings into executable plans."""

import json
from functools import lru_cache
from typing import NamedTuple

from .native import METHODS, ROOT, SCHEDULES
from .tiling import Tiles, choose_tiles


@lru_cache(maxsize=2)
def heuristic(single):
    mode = "single" if single else "multi"
    path = ROOT / "data" / f"empirical_heuristic_{mode}_threaded.json"
    return json.loads(path.read_text())


class Candidate(NamedTuple):
    planner: str
    method: str
    schedule: str
    tiles: Tiles
    load_balance: bool
    sparse_a: bool
    tlb_entries: int
    sparse_model: bool

    @property
    def name(self):
        flags = "_LB" if self.load_balance else ""
        if self.tlb_entries:
            flags += f"_TLB{self.tlb_entries}"
        if self.sparse_a:
            flags += "_SA"
        return f"{self.method}_{self.schedule}{flags}"

    def measure_args(self):
        return dict(
            planner=self.planner,
            method=self.method,
            schedule=self.schedule,
            load_balance=self.load_balance,
            **self.tiles._asdict(),
        )


def _heuristic_methods(sparsity, n, threads, planner, lanes, itemsize):
    sparsity = round(sparsity, 2)
    for interval, widths in heuristic(threads == 1).items():
        low, high = map(float, interval[1:-1].split(","))
        if low < sparsity <= high:
            names = list(widths.get(str(n), ()))
            if planner != "contiguous" or not names:
                return names
            # For sparse FP64 on 512-bit vectors, two rows need only three
            # patterns. Eight vectors per row cover 128 columns in two passes.
            if threads > 1 and sparsity > 0.9 and itemsize == 8 and lanes == 8:
                if n == 128:
                    names.append("NANO_M2N8_NKM_LB_SA_identity")
                elif n == 32:
                    names.append("NANO_M2N4_NKM_LB_SA_identity")
            if n != 32:
                return names
            # At width 32 the published balanced plans all cap K for the TLB.
            # For very sparse inputs, also try balancing contiguous rows with
            # a cache-sized K tile so we can avoid many nearly empty blocks.
            if threads > 1 and sparsity > 0.9:
                names.append("NANO_M8N2_NKM_LB_SA_orig")
            # Four-row panels give workers finer cuts. Pick a register tile
            # that covers all 32 columns in one pass over the packed values.
            if n in (2 * lanes, 4 * lanes):
                shape = f"M4N{n // lanes}"
                names.append(f"NANO_{shape}_NKM_SA_identity")
                if threads > 1:
                    names.append(f"NANO_{shape}_NKM_LB_SA_identity")
            return names
    return ()


def _options(names, methods):
    if not names:
        for method in methods or METHODS:
            for order in SCHEDULES:
                yield method, order, False, True, 0
        return
    for name in names:
        _, shape, order, *flags, mapping = name.split("_")
        method = f"{shape}_{mapping}"
        if method not in METHODS or order not in SCHEDULES:
            raise ValueError(f"unsupported heuristic method {name}")
        pages = 0
        for flag in flags:
            if flag.startswith("TLB"):
                pages = int(flag[3:])
            elif flag not in ("SA", "LB"):
                raise ValueError(f"unknown heuristic option {flag}")
        yield method, order, "LB" in flags, "SA" in flags, pages


def candidates(
    m,
    k,
    n,
    nnz,
    threads,
    lanes,
    *,
    planner="paper",
    methods=None,
    schedule=None,
    m_tile=None,
    k_tile=None,
    n_tile=None,
    cache=None,
    load_balance=None,
    sparse_a=None,
    tlb_entries=None,
    itemsize=4,
):
    """Resolve the paper flags and deduplicate identical executable plans."""
    names = (
        _heuristic_methods(1 - nnz / (m * k), n, threads, planner, lanes, itemsize)
        if methods is None
        else ()
    )
    plans = {}
    for method, order, balance, sparse, pages in _options(names, methods):
        mr, vectors = map(int, method.split("_")[0][1:].split("N"))
        if load_balance is not None:
            balance = load_balance
        if sparse_a is not None:
            sparse = sparse_a
        # SA is part of the published method name. The original executor
        # passes sparse_a=true even when the method omits that tag.
        sparse_model = True if planner == "paper" and sparse_a is None else sparse
        if tlb_entries is not None:
            pages = tlb_entries
        if k_tile is not None:
            pages = 0  # An explicit K size overrides heuristic caps.
        tiles = choose_tiles(
            m,
            k,
            n,
            nnz,
            threads,
            mr,
            vectors * lanes,
            planner=planner,
            cache=cache,
            sparse_a=sparse_model,
            tlb_entries=pages,
            itemsize=itemsize,
            m_tile=m_tile,
            k_tile=k_tile,
            n_tile=n_tile,
        )
        orders = SCHEDULES if schedule == "both" else (schedule or order,)
        for selected in orders:
            key = (
                method,
                selected,
                tiles,
                balance and (planner == "paper" or threads > 1),
            )
            plans.setdefault(
                key,
                Candidate(
                    planner,
                    method,
                    selected,
                    tiles,
                    balance,
                    sparse,
                    pages,
                    sparse_model,
                ),
            )
    return list(plans.values())
