# Using the Mojo kernels

[Run the example](../examples/pack_once.mojo) from the repository root with `uv run mojo run -I mojo examples/pack_once.mojo`. To use the library in another Mojo program, put the [mojo directory](../mojo/) on the module search path with `-I`. The library needs no Python wrapper, external mappings, or generated headers.

## Pack once, multiply many times

```mojo
from patterns import Split8
from spmm import Packed

def main() raises:
    var a = Packed[Split8](3, [0, 2, 3], [0, 2, 1], [1, 2, 3])
    var c: List[Float32] = [0, 0]
    a.multiply([1, 2, 3], c, 1)
    a.multiply([4, 5, 6], c, 1)
    print(c)  # [16.0, 15.0]
```

`Packed` takes the column count K, zero-based CSR row offsets, column indices, and scalar values. The default is float32. For double precision use `Packed[Split8, 2, DType.float64]` and `List[Float64]` operands. The second parameter sets the number of SIMD vectors per register tile. Zero selects the architecture default. Indices must increase strictly within each row. The packed object owns its data. Pass `k_tile` to block the reduction, or leave it at zero for one pass.

`multiply(b, c, n)` takes contiguous row-major lists for B (K × N) and C (M × N). Use finite inputs because padded patterns multiply some zeros explicitly. The default overwrites C. Supply `bias` for one starting value per row or `accumulate=True` to start from C. Optional `clamp=(lo, hi)` runs after the last K block.

## Outer tile schedules

The two orders in the paper heuristics use the same packed operand. The schedule is a compile-time argument to `multiply`. K blocks are fixed at packing time. M and N tile sizes can change on every call.

```mojo
from spmm import KNM, NKM, Packed
from patterns import Split8

# For a sorted CSR matrix A and row-major B and C
var a = Packed[Split8](k, offsets, indices, values, k_tile=256)
a.multiply[KNM](b, c, n, m_tile=64, n_tile=64)
a.multiply[NKM](b, c, n, m_tile=64, n_tile=64)
```

The C++ schedule names list cache loops from innermost to outermost. Each [loop nest](../mojo/spmm.mojo) calls the same panel kernel inside an M × N tile.

| Schedule | Outer to inner | Reuse within the innermost loop |
| --- | --- | --- |
| `KNM` | M → N → K | One output tile across K blocks |
| `NKM` (default) | M → K → N | One packed A tile across N tiles |

The orders visit tiles in the same sequence if K or N has only one block. To test the difference, choose `k_tile < k` and `n_tile < n`. Zero spans the whole corresponding dimension of the call. M tiles round up to a multiple of the policy’s panel height. N tiles allow any width and use the full dense row stride, including for partial vectors. A first K block initializes the output even if it is empty. Only the last K block applies the clamp.

The benchmark plans sizes before packing. You can reuse the [cache planner](benchmark.md#cache-sizing-and-work-distribution) from Python with a policy or an explicit kernel. Pass the register width in scalar elements, including the SIMD lane count.

```python
from mojo_bench import choose_tiles, measure

k, offsets, cols = matrix
tiles = choose_tiles(len(offsets) - 1, k, n, len(cols), threads,
                     mr=4, nr=4 * lib.vector_lanes(), tlb_entries=64,
                     itemsize=lib.itemsize, planner="paper")
result = measure(lib, matrix, "M4N4_identity", n, threads,
                 planner="paper", load_balance=True, **tiles._asdict())
```

Direct Mojo callers choose their own tile sizes. The CLI uses the paper planner by default. The lower-level `choose_tiles` and `measure` functions default to contiguous ranges, so pass the same planner to both. `build(dtype="float64")` compiles a double-precision sweep.

The paper planner assigns whole M tiles and can pass a permutation of panel indices as `order` to `Packed`. Packing visits panels in that order. Output stores, bias and accumulation still use the original row numbers. The contiguous planner calls `partition_rows` once during setup. Each worker owns every K block for its output rows.

## What a policy controls

In each panel of rows, a sparse column has one bit per occupied row. Bit zero represents the first row. [patterns.mojo](../mojo/patterns.mojo) builds a table that maps every input mask to one or more kernels.

| Policy | Packing rule | Original mapping |
| --- | --- | --- |
| `Exact2` | Use all three nonempty two-row patterns | Mojo extension |
| `Exact4` | Use all 15 nonempty four-row patterns | `61fee` |
| `Padded4` | Pad pairs to three rows | `da01e` |
| `Padded8` | Choose one covering mask per column | `747f9` |
| `Split8` | Allow an alternating mask plus one singleton | `400fa` |

For example, the mask 86 maps to 255 under `Padded8` and to 85 plus 2 under `Split8`. Splitting reduces the number of row updates from eight to five, at the cost of visiting the same row of B twice.

[spmm.mojo](../mojo/spmm.mojo) groups columns and values by mask. The matrix owns three contiguous arrays for pattern counts, column indices and values. Each panel stores two offsets because a column can supply several values. The count offset follows from the panel index and the number of patterns. An extra pair of offsets marks the end of the last panel. `storage_bytes()` reports the three arrays’ logical sizes and excludes the offsets and unused capacity.

[kernel.mojo](../mojo/kernel.mojo) specializes the vector loads and fused multiply-adds for each mask and handles incomplete tiles. A direct `multiply` call uses one thread. The benchmark distributes disjoint row panels across workers.

## Embed an explicit mapping

Two policies can choose different splits from the same kernel masks. `Mapped` stores each decision explicitly. Here a fully occupied two-row column uses both singletons.

```mojo
from patterns import Mapped
from spmm import Packed

comptime Singles = Mapped[
    2, 2, [1, 2], 2,
    [[-1, -1], [0, -1], [1, -1], [0, 1]],
]
comptime Matrix = Packed[Singles, 2]
```

The arguments are the panel height, kernel count, kernel masks, maximum split length, and a table indexed by input mask. Table entries are zero-based kernel indices with `-1` for unused slots. Mojo checks that every occupied row appears exactly once. Unoccupied rows may receive zero padding.

The [Python policy interface](benchmark.md#mapping-policies) can produce this declaration from a solver result. The compiled program uses the table during packing and only the packed streams during multiplication.
