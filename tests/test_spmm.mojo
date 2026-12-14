from std.testing import assert_equal
from patterns import Policy, Exact2, Exact4, Padded4, Padded8, Split8, Mapped
from spmm import KNM, NKM, Packed, partition_rows
from std.sys import is_defined, simd_width_of, size_of
from std.builtin.globals import global_constant


comptime dtype = DType.float64 if is_defined["SPMM_FP64"]() else DType.float32
comptime Value = Scalar[dtype]
comptime lanes = simd_width_of[dtype]()


def exercise[P: Policy]() raises:
    # Include every possible mask, an empty row and a short final panel.
    comptime k = 1 << P.rows
    comptime m = 2 * P.rows + 1
    comptime n = Packed[P, 0, dtype].nr * lanes + lanes + 1
    var offsets: List[Int] = [0]
    var indices: List[Int] = []
    var values: List[Value] = []
    var bias: List[Value] = []
    for r in range(m):
        bias.append(Value(r - 3))
        for col in range(k):
            if r != P.rows and col & (1 << (r % P.rows)):
                indices.append(col)
                values.append(Value((r + col) % 7 - 3))
        offsets.append(len(indices))

    var b = List[Value]()
    for i in range(k * n):
        b.append(Value(i % 13 - 6))
    var expected = List[Value](length=m * n, fill=0)
    for r in range(m):
        for p in range(offsets[r], offsets[r + 1]):
            for j in range(n):
                expected[r * n + j] += values[p] * b[indices[p] * n + j]

    var tiles: Array[Int, 2] = [0, 13]
    for kc in tiles:
        var a = Packed[P, 0, dtype](k, offsets, indices, values, k_tile=kc)
        var c = List[Value](length=m * n, fill=7)
        a.multiply(b, c, n)
        assert_equal(c, expected)
        a.multiply(b, c, n, accumulate=True)
        for i in range(m * n):
            assert_equal(c[i], 2 * expected[i])
        a.multiply(b, c, n, bias=bias, clamp=(Value(-5), Value(11)))
        for i in range(m * n):
            assert_equal(
                c[i],
                min(Value(11), max(Value(-5), expected[i] + bias[i // n])),
            )


def test_schedules() raises:
    # Multiple cache tiles along all axes, unaligned N, and a short final panel.
    # Rows 0..3 have an empty first K block. Rows 4..7 have an empty last one.
    comptime m = 17
    comptime k = 10
    comptime nc = 3 * lanes + 1
    comptime n = 2 * nc + 3
    var offsets: List[Int] = [0]
    var cols: List[Int] = []
    var values: List[Value] = []
    var bias: List[Value] = []
    for r in range(m):
        bias.append(Value(r - 8))
        for col in range(k):
            if (r < 4 and col < 3) or (4 <= r and r < 8 and col >= 6) or r == 8:
                continue
            cols.append(col)
            values.append(Value((r + col) % 5 - 2))
        offsets.append(len(cols))

    var b = List[Value]()
    for i in range(k * n):
        b.append(Value(i % 11 - 5))
    var expected = List[Value](length=m * n, fill=0)
    for r in range(m):
        for p in range(offsets[r], offsets[r + 1]):
            for j in range(n):
                expected[r * n + j] += values[p] * b[cols[p] * n + j]

    # Move the short final panel to the front. Stores, bias and accumulation
    # must still use the original row number for both loop orders.
    var a = Packed[Exact4, 2, dtype](
        k, offsets, cols, values, k_tile=3, order=[4, 2, 0, 3, 1]
    )
    comptime orders: Array[Int, 2] = [KNM, NKM]
    comptime for i in range(2):
        comptime order = orders[i]
        var c = List[Value](length=m * n, fill=-999)
        a.multiply[order](b, c, n, m_tile=5, n_tile=nc)
        assert_equal(c, expected)
        a.multiply[order](b, c, n, m_tile=8, n_tile=nc, accumulate=True)
        for j in range(m * n):
            assert_equal(c[j], 2 * expected[j])
        a.multiply[order](
            b,
            c,
            n,
            m_tile=8,
            n_tile=nc,
            bias=bias,
            clamp=(Value(-3), Value(7)),
        )
        for j in range(m * n):
            assert_equal(
                c[j],
                min(Value(7), max(Value(-3), expected[j] + bias[j // n])),
            )
        a.multiply[order](b, c, n, m_tile=1, n_tile=1)
        assert_equal(c, expected)


def test_panel_streams() raises:
    # An empty row pair, a two-row column and a singleton. Both the column
    # count and value count can change independently across empty K blocks.
    var a = Packed[Exact2, 8, dtype](
        5,
        [0, 2, 3, 3, 3, 4],
        [0, 4, 0, 1],
        [2, 3, 5, 7],
        k_tile=2,
        order=[2, 0, 1],
    )
    comptime n = 8 * lanes + 1
    var b = List[Value](length=5 * n, fill=1)
    var c = List[Value](length=5 * n, fill=9)
    a.multiply(b, c, n, clamp=(Value(1), Value(6)))
    var expected: List[Value] = [5, 5, 1, 1, 6]
    for r in range(5):
        for j in range(n):
            assert_equal(c[r * n + j], expected[r])
    # Nine panels with three counts each, three columns and four values.
    assert_equal(a.storage_bytes(), 4 * (9 * 3 + 3) + 4 * size_of[Value]())


def test_partition() raises:
    # Concentrate every nonzero in the first two panels.
    var offsets: List[Int] = [0, 10, 20, 30, 40]
    for _ in range(12):
        offsets.append(40)
    var equal: List[Int] = [0, 8, 16]
    var balanced: List[Int] = [0, 2, 16]
    assert_equal(partition_rows(offsets, 2, 2, False), equal)
    assert_equal(partition_rows(offsets, 2, 2, True), balanced)

    # Even a single dominant panel cannot leave a worker with an invalid range.
    offsets[16] = 10000
    for workers in range(1, 10):
        var cuts = partition_rows(offsets, 3, workers, True)
        assert_equal(len(cuts), min(6, workers) + 1)
        assert_equal(cuts[0], 0)
        assert_equal(cuts[len(cuts) - 1], 16)
        for i in range(len(cuts) - 1):
            assert_equal(cuts[i] % 3, 0)
            assert_equal(cuts[i] < cuts[i + 1], True)
    # Empty panels still have an output cost.
    var empty = List[Int](length=17, fill=0)
    assert_equal(partition_rows(empty, 4, 2, True), equal)


def main() raises:
    test_partition()
    test_schedules()
    test_panel_streams()
    exercise[Exact2]()
    # A fully occupied two-row column must use both singletons.
    comptime Singles = Mapped[
        2, 2, [1, 2], 2, [[-1, -1], [0, -1], [1, -1], [0, 1]]
    ]
    exercise[Singles]()

    exercise[Exact4]()
    exercise[Padded4]()
    exercise[Padded8]()
    exercise[Split8]()
    ref split = global_constant[Split8.codes]()
    ref padded = global_constant[Padded8.codes]()
    ref masks = global_constant[Split8.masks]()
    assert_equal(masks[split[86][0]], 85)
    assert_equal(masks[split[86][1]], 2)
    assert_equal(masks[padded[86][0]], 255)
    var empty = Packed[Exact4, 0, dtype](0, [0, 0, 0], [], [])
    var c: List[Value] = [1, 2]
    empty.multiply([], c, 1)
    assert_equal(c, List[Value](length=2, fill=0))
    var zero_width: List[Value] = []
    empty.multiply([], zero_width, 0)

    var rejected = False
    try:
        _ = Packed[Exact4, 0, dtype](2, [0, 2], [1, 1], [1, 1])
    except:
        rejected = True
    assert_equal(rejected, True)
    rejected = False
    try:
        empty.multiply([], c, 2)
    except:
        rejected = True
    assert_equal(rejected, True)
    var bad_orders: List[List[Int]] = [[0], [0, 0], [-1, 0], [0, 2]]
    for invalid in bad_orders:
        rejected = False
        try:
            _ = Packed[Exact4, 0, dtype](
                1, [0, 0, 0, 0, 0, 0], [], [], order=invalid.copy()
            )
        except:
            rejected = True
        assert_equal(rejected, True)
    print("All Mojo SpMM tests passed")
