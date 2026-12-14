"""The original executor's tile sizes and static M-tile scheduling.

The published implementation uses get_cache_dims_4 with alpha_n = beta = 1.
Keep its rounding and expression order here so experiments can reproduce it.
"""

from math import sqrt
from struct import Struct

_float = Struct("f")


def _float32(x):
    return _float.unpack(_float.pack(x))[0]


def _ceildiv(a, b):
    return (a + b - 1) // b


def _m_tile(m, mr, threads, height):
    """Find a panel-aligned divisor, then balance the number of M tiles."""
    mc = min(height, m // threads) // mr * mr
    while mc and m % mc:
        mc -= mr
    mc = max(mr, mc)
    tasks = _ceildiv(m, mc)
    extra = tasks % threads
    if extra:
        tasks -= extra
        if extra > 0.75 * threads:
            tasks += threads
        tasks = max(threads, tasks)
        mc = _ceildiv(m, tasks * mr) * mr
    return min(mc, m)


def paper_tiles(m, k, n, nnz, threads, mr, nr, cache, sparse_a, tlb_entries, itemsize):
    """Return (Mc, Kc, Nc) for the paper configuration before overrides."""
    # The reference pads the last row panel before estimating density.
    m = _ceildiv(m, mr) * mr
    weight = _float32(3 * _float32(nnz / (m * k))) if sparse_a else 1.0

    # In the original L2 expression only the square root is divided by 2a.
    kc = k
    if weight:
        b = 2 * nr
        l2 = cache.l2 * 4 / itemsize
        estimate = -b + sqrt(b * b + 8 * weight * l2) / (2 * weight)
        kc = min(k, max(1, int(estimate)))
    if tlb_entries and (n * kc * itemsize) // cache.page_size > tlb_entries:
        kc = max(1, tlb_entries * cache.page_size // (n * itemsize))

    height = int(sqrt(cache.l3 / (2 * itemsize * threads * (weight + 1 + threads))))
    height = max(mr, height // mr * mr)
    mc = _m_tile(m, mr, threads, height)

    # Nc uses the L3 estimate before M tiles are redistributed.
    if m < threads * height:
        height = (m // threads // mr + 1) * mr
    nc = max(nr, threads * height // nr * nr)
    nc = _ceildiv(min(nc, n), nr) * nr
    return mc, kc, nc


def static_cuts(m, mc, workers):
    """OpenMP schedule(static) assigns extra whole tiles to the first workers."""
    count, extra = divmod(_ceildiv(m, mc), workers)
    return [min(m, mc * (w * count + min(w, extra))) for w in range(workers + 1)]


def panel_order(offsets, mr, mc):
    """Alternate cheap and expensive panels across M tiles, with stable ties."""
    m = len(offsets) - 1
    count = _ceildiv(m, mr)
    per_tile = min(count, mc // mr)

    def cost(i):
        return offsets[min(m, (i + 1) * mr)] - offsets[i * mr]

    ranked = sorted(range(count), key=cost)
    order = [0] * count
    low, high = 0, count - 1
    for offset in range(per_tile):
        for slot in range(offset, count, per_tile):
            if offset % 2:
                order[slot] = ranked[high]
                high -= 1
            else:
                order[slot] = ranked[low]
                low += 1
    return order
