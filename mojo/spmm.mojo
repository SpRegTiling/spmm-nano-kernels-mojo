"""Pack sorted CSR once and multiply by row-major dense matrices."""

from std.builtin.globals import global_constant
from patterns import Policy, lookup
from std.sys import size_of
from kernel import panel, regs4, regs8


# The paper names schedules starting at the innermost cache loop.
comptime KNM = 0  # M -> N -> K
comptime NKM = 1  # M -> K -> N


def partition_rows(
    offsets: List[Int], mr: Int, workers: Int, load_balance: Bool
) raises -> List[Int]:
    """Split sorted CSR into contiguous ranges of whole register panels."""
    if mr <= 0 or workers <= 0 or len(offsets) < 2:
        raise Error("Invalid worker partition")
    var m = len(offsets) - 1
    var groups = (m + mr - 1) // mr
    var count = min(workers, groups)
    var cuts: List[Int] = [0]
    for w in range(1, count):
        var group = w * groups // count
        if load_balance:
            # Prefix cost includes one output row even when it has no nonzeros.
            # Leave at least one panel for every remaining worker.
            var target = (offsets[m] + m) * w // count
            var first = cuts[len(cuts) - 1] // mr + 1
            var lo = first
            var hi = groups - (count - w)
            while lo < hi:
                var mid = (lo + hi) // 2
                var row = mid * mr
                if offsets[row] + row < target:
                    lo = mid + 1
                else:
                    hi = mid
            group = lo
            if group > first:
                var r = group * mr
                var prev = r - mr
                if target - (offsets[prev] + prev) < (offsets[r] + r) - target:
                    group -= 1
        cuts.append(group * mr)
    cuts.append(m)
    return cuts^


@fieldwise_init
struct _Panel(Copyable, Movable):
    """Start offsets in the shared column and value streams."""

    var column: Int
    var value: Int


struct Packed[P: Policy, vectors: Int = 0, dtype: DType = DType.float32](
    Movable
):
    """A fixed sparse left operand. The mapping policy specializes both stages.
    """

    comptime Value = Scalar[Self.dtype]
    comptime mr = Self.P.rows
    comptime nr = Self.vectors if Self.vectors else (
        regs4 if Self.mr == 4 else regs8
    )

    var m: Int
    var k: Int
    var _blocks: Int
    var _panels: List[_Panel]
    var _counts: List[UInt32]
    var _columns: List[UInt32]
    var _values: List[Self.Value]
    var _order: List[Int]

    def __init__(
        out self,
        k: Int,
        offsets: List[Int],
        indices: List[Int],
        values: List[Self.Value],
        *,
        k_tile: Int = 0,
        var order: List[Int] = [],
    ) raises:
        comptime assert (
            Self.dtype == DType.float32 or Self.dtype == DType.float64
        ), "Expected float32 or float64"
        if k < 0 or k > 0xFFFFFFFF or k_tile < 0:
            raise Error("Invalid K dimension or tile size")
        if (
            not offsets
            or offsets[0] != 0
            or offsets[len(offsets) - 1] != len(indices)
            or len(indices) != len(values)
        ):
            raise Error("Inconsistent CSR lengths")
        for row in range(len(offsets) - 1):
            var lo = offsets[row]
            var hi = offsets[row + 1]
            if hi < lo or hi > len(indices):
                raise Error("Invalid CSR row offsets")
            var prev = -1
            for pos in range(lo, hi):
                if indices[pos] <= prev or indices[pos] >= k:
                    raise Error(
                        "CSR indices must increase within each row and be in"
                        " range"
                    )
                prev = indices[pos]

        self.m = len(offsets) - 1
        self.k = k
        var kc = max(1, min(k_tile, k) if k_tile else k)
        self._blocks = max(1, (k + kc - 1) // kc)
        var count = (self.m + Self.mr - 1) // Self.mr
        var panels = count * self._blocks
        self._panels = List[_Panel](capacity=panels + 1)
        self._counts = List[UInt32](capacity=panels * Self.P.size)
        self._columns = List[UInt32](capacity=max(1, len(indices)))
        self._values = List[Self.Value](capacity=max(1, len(values)))
        # Pack in scheduler order, retaining the original row for stores.
        if order:
            if len(order) != count:
                raise Error("Panel order must cover every panel")
            var seen = List[Bool](length=count, fill=False)
            for i in range(count):
                var index = order[i]
                if index < 0 or index >= count or seen[index]:
                    raise Error("Expected a permutation of panel indices")
                seen[index] = True
        self._order = order^
        for slot in range(0, self.m, Self.mr):
            var row = (
                self._order[slot // Self.mr] * Self.mr if self._order else slot
            )
            var rows = min(Self.mr, self.m - row)
            var cursor = Array[Int, Self.mr](fill=0)
            for r in range(rows):
                cursor[r] = offsets[row + r]
            for block in range(self._blocks):
                var end = min(k, (block + 1) * kc)
                self._pack(row, rows, end, cursor, offsets, indices, values)
        # One past the last panel, including when its final K block is empty.
        self._panels.append(_Panel(len(self._columns), len(self._values)))

    def _pack(
        mut self,
        row: Int,
        rows: Int,
        end: Int,
        mut cursor: Array[Int, Self.mr],
        offsets: List[Int],
        indices: List[Int],
        values: List[Self.Value],
    ):
        ref codes = global_constant[lookup[Self.P]()]()
        ref masks = global_constant[Self.P.masks]()
        var cols = Array[List[UInt32], Self.P.size](fill=[])
        var vals = Array[List[Self.Value], Self.P.size](fill=[])

        # Merge sorted rows, visiting only occupied columns.
        while True:
            var col = end
            for r in range(rows):
                if cursor[r] < offsets[row + r + 1]:
                    col = min(col, indices[cursor[r]])
            if col == end:
                break

            var raw = 0
            var data = Array[Self.Value, Self.mr](fill=0)
            for r in range(rows):
                var i = cursor[r]
                if i < offsets[row + r + 1] and indices[i] == col:
                    raw |= 1 << r
                    data[r] = values[i]
                    cursor[r] += 1

            for code in codes[raw]:
                if code < 0:
                    break
                cols[code].append(UInt32(col))
                for r in range(Self.mr):
                    if masks[code] & (1 << r):
                        vals[code].append(data[r])

        self._panels.append(_Panel(len(self._columns), len(self._values)))
        for p in range(Self.P.size):
            self._counts.append(UInt32(len(cols[p])))
            self._columns.extend(cols[p][:])
            self._values.extend(vals[p][:])

    def multiply[
        schedule: Int = NKM
    ](
        self,
        b: List[Self.Value],
        mut c: List[Self.Value],
        n: Int,
        *,
        m_tile: Int = 0,
        n_tile: Int = 0,
        bias: List[Self.Value] = [],
        accumulate: Bool = False,
        clamp: Optional[Tuple[Self.Value, Self.Value]] = None,
    ) raises:
        """Reuse packed K blocks with either schedule and runtime M and N tiles.
        """
        if m_tile < 0 or n_tile < 0:
            raise Error("Tile sizes must be nonnegative")
        if n < 0 or (n == 0 and (len(b) != 0 or len(c) != 0)):
            raise Error("Invalid N dimension")
        if n and (
            len(b) % n
            or len(c) % n
            or len(b) // n != self.k
            or len(c) // n != self.m
        ):
            raise Error("Expected B[K,N] and C[M,N]")
        if bias and (len(bias) != self.m or accumulate):
            raise Error("Use either row bias or accumulation")
        if clamp and not (clamp.value()[0] <= clamp.value()[1]):
            raise Error("Invalid clamp interval")
        if n == 0:
            return

        self._multiply_rows[schedule](
            b,
            c.unsafe_ptr(),
            n,
            0,
            self.m,
            m_tile,
            n_tile,
            bias,
            accumulate,
            clamp,
        )

    def storage_bytes(self) -> Int:
        """Bytes in the three packed streams, excluding allocator overhead."""
        return 4 * (len(self._counts) + len(self._columns)) + size_of[
            Self.Value
        ]() * len(self._values)

    def _multiply_rows[
        schedule: Int, o: MutOrigin
    ](
        self,
        b: List[Self.Value],
        c: Pointer[Self.Value, o],
        n: Int,
        start: Int,
        end: Int,
        m_tile: Int,
        n_tile: Int,
        bias: List[Self.Value] = [],
        accumulate: Bool = False,
        clamp: Optional[Tuple[Self.Value, Self.Value]] = None,
    ):
        """Tile a worker's disjoint, panel-aligned range. Only M is parallel."""
        comptime assert schedule == KNM or schedule == NKM, "Unknown schedule"
        if start >= end:
            return
        # Never split a packed register panel between adjacent M tiles.
        var mc = min(m_tile, end - start) if m_tile else end - start
        mc = ((mc + Self.mr - 1) // Self.mr) * Self.mr
        var nc = min(n_tile, n) if n_tile else n

        @__parameter
        def visit(row_start: Int, col_start: Int, block: Int):
            """One Mc × Nc output tile, reduced over one packed K block."""
            var row_end = min(row_start + mc, end)
            var col_end = min(col_start + nc, n)
            var load = accumulate or block != 0
            var final_clamp = clamp if block + 1 == self._blocks else None
            for slot in range(row_start, row_end, Self.mr):
                var index = slot // Self.mr
                var row = self._order[index] * Self.mr if self._order else slot
                var part = index * self._blocks + block
                ref p = self._panels[part]
                # An empty first block must still initialize C. An empty final
                # block must still apply a requested clamp.
                if (
                    load
                    and not final_clamp
                    and p.column == self._panels[part + 1].column
                ):
                    continue
                var rows = min(Self.mr, self.m - row)
                var initial = Array[Self.Value, Self.mr](fill=0)
                if bias and not load:
                    for r in range(rows):
                        initial[r] = bias[row + r]
                panel[Self.dtype, Self.mr, Self.nr, Self.P.size, Self.P.masks](
                    c.unsafe_offset(row * n),
                    b.unsafe_ptr(),
                    self._counts.unsafe_ptr().unsafe_offset(part * Self.P.size),
                    self._columns.unsafe_ptr().unsafe_offset(p.column),
                    self._values.unsafe_ptr().unsafe_offset(p.value),
                    n,
                    rows,
                    initial,
                    load,
                    final_clamp,
                    col_start,
                    col_end,
                )

        for i in range(start, end, mc):
            comptime if schedule == KNM:
                for j in range(0, n, nc):
                    for block in range(self._blocks):
                        visit(i, j, block)
            else:
                for block in range(self._blocks):
                    for j in range(0, n, nc):
                        visit(i, j, block)
