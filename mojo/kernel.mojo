from std.sys import simd_width_of

# Default register counts follow the vector width of the target architecture.
comptime lanes = simd_width_of[DType.float32]()
comptime regs4 = 3 if lanes == 8 else 6
comptime regs8 = 1 if lanes == 8 else 3


def count_bits[rows: Int](mask: Int) -> Int:
    var total = 0
    for r in range(rows):
        total += (mask >> r) & 1
    return total


@always_inline
def _broadcast[
    dtype: DType, width: Int, nnz: Int, i: Int
](a: Pointer[Scalar[dtype], _], start: Int) -> SIMD[dtype, width]:
    # Give NEON a complete four-value load for lane FMAs. Never read
    # beyond the packed values when a pattern ends in a partial group.
    comptime Vec = SIMD[dtype, width]
    comptime group = (i // 4) * 4
    comptime if dtype == DType.float32 and width == 4 and group + 4 <= nnz:
        var values = a.unsafe_load[width=4](start + group)
        return Vec(values[i % 4])
    else:
        return Vec(a[unsafe_offset=start + i])


@always_inline
def panel[
    dtype: DType,
    mr: Int,
    nr: Int,
    size: Int,
    masks: Array[Int, size],
    o: MutOrigin,
](
    c: Pointer[Scalar[dtype], o],
    b: Pointer[Scalar[dtype], _],
    counts: Pointer[UInt32, _],
    cols: Pointer[UInt32, _],
    a: Pointer[Scalar[dtype], _],
    n: Int,
    rows: Int,
    initial: Array[Scalar[dtype], mr],
    load: Bool,
    clamp: Optional[Tuple[Scalar[dtype], Scalar[dtype]]],
    start_col: Int,
    end_col: Int,
):
    comptime width = simd_width_of[dtype]()
    # The tile bounds limit the stores. The row stride of both B and C stays N.
    var cols_in_tile = end_col - start_col
    var full = end_col - cols_in_tile % (nr * width)
    var tail = end_col - cols_in_tile % width
    tiles[dtype, mr, nr, size, masks, width](
        c, b, counts, cols, a, n, rows, initial, load, clamp, start_col, full
    )
    # Most cache tiles end on a register boundary and need no cleanup.
    if full == end_col:
        return
    tiles[dtype, mr, 1, size, masks, width](
        c, b, counts, cols, a, n, rows, initial, load, clamp, full, tail
    )
    if tail < end_col:
        tiles[dtype, mr, 1, size, masks, 1](
            c, b, counts, cols, a, n, rows, initial, load, clamp, tail, end_col
        )


@always_inline
def tiles[
    dtype: DType,
    mr: Int,
    nr: Int,
    size: Int,
    masks: Array[Int, size],
    width: Int,
    o: MutOrigin,
](
    c: Pointer[Scalar[dtype], o],
    b: Pointer[Scalar[dtype], _],
    counts: Pointer[UInt32, _],
    cols: Pointer[UInt32, _],
    a: Pointer[Scalar[dtype], _],
    n: Int,
    rows: Int,
    initial: Array[Scalar[dtype], mr],
    load: Bool,
    clamp: Optional[Tuple[Scalar[dtype], Scalar[dtype]]],
    start_col: Int,
    end_col: Int,
):
    comptime Vec = SIMD[dtype, width]
    for j in range(start_col, end_col, nr * width):
        var acc = Array[Vec, mr * nr](fill=Vec(0))
        comptime for r in range(mr):
            comptime for t in range(nr):
                if load and r < rows:
                    acc[r * nr + t] = c.unsafe_load[width=width](
                        r * n + j + t * width
                    )
                else:
                    acc[r * nr + t] = Vec(initial[r])

        # The mask and packed value offset within each column are static.
        var k = 0
        var v = 0
        comptime for p in range(size):
            comptime mask = masks[p]
            for _ in range(Int(counts[unsafe_offset=p])):
                var start = Int(cols[unsafe_offset=k]) * n + j
                k += 1
                comptime nnz = count_bits[mr](mask)
                comptime for t in range(nr):
                    var rhs = b.unsafe_load[width=width](start + width * t)
                    comptime for r in range(mr):
                        comptime if (mask & (1 << r)) != 0:
                            comptime i = count_bits[r](mask)
                            var av = _broadcast[dtype, width, nnz, i](a, v)
                            acc[r * nr + t] = av.fma(rhs, acc[r * nr + t])
                v += nnz

        comptime for r in range(mr):
            comptime for t in range(nr):
                if r < rows:
                    var x = acc[r * nr + t]
                    if clamp:
                        var bounds = clamp.value()
                        x = min(max(x, Vec(bounds[0])), Vec(bounds[1]))
                    c.unsafe_store(r * n + j + t * width, x)
