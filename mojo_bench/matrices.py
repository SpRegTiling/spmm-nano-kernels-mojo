"""Read structural CSR for the paper's DLMC and Matrix Market inputs."""

from array import array


def _smtx(stream, header):
    m, k, nnz = map(int, header.split(","))
    offsets = array("I", map(int, stream.readline().split()))
    indices = array("I", map(int, stream.readline().split()))
    if (
        m <= 0
        or k <= 0
        or len(offsets) != m + 1
        or offsets[0]
        or offsets[-1] != nnz
        or len(indices) != nnz
    ):
        raise ValueError("inconsistent SMTX dimensions")
    for r in range(m):
        lo, hi = offsets[r], offsets[r + 1]
        if hi < lo or hi > nnz:
            raise ValueError("invalid SMTX row offsets")
        row = sorted(indices[lo:hi])
        if row and (row[-1] >= k or len(set(row)) != len(row)):
            raise ValueError("invalid or duplicate SMTX column")
        indices[lo:hi] = array("I", row)
    return k, offsets, indices


def _market(stream, header):
    banner, kind, layout, field, symmetry = header.lower().split()
    if (banner, kind, layout) != ("%%matrixmarket", "matrix", "coordinate"):
        raise ValueError("expected a Matrix Market coordinate matrix")
    if field not in ("real", "integer", "pattern") or symmetry not in (
        "general",
        "symmetric",
    ):
        raise ValueError("unsupported Matrix Market field or symmetry")
    lines = (
        line for line in stream if line.strip() and not line.lstrip().startswith("%")
    )
    m, k, nnz = map(int, next(lines, "").split())
    if m <= 0 or k <= 0 or (symmetry == "symmetric" and m != k):
        raise ValueError("invalid Matrix Market dimensions")
    rows = [[] for _ in range(m)]
    count = 0
    for line in lines:
        r, col = map(int, line.split()[:2])
        if not (1 <= r <= m and 1 <= col <= k):
            raise ValueError("Matrix Market coordinate out of range")
        rows[r - 1].append(col - 1)
        if symmetry == "symmetric" and r != col:
            rows[col - 1].append(r - 1)
        count += 1
    if count != nnz:
        raise ValueError("Matrix Market entry count mismatch")
    offsets, indices = array("I", [0]), array("I")
    for row in rows:
        indices.extend(sorted(set(row)))
        offsets.append(len(indices))
    return k, offsets, indices


def read_matrix(path):
    with path.open() as stream:
        header = stream.readline()
        reader = _market if header.startswith("%%MatrixMarket") else _smtx
        k, offsets, indices = reader(stream, header)
    if k > 2**32 - 1 or offsets.itemsize != 4:
        raise ValueError("the benchmark requires 32-bit CSR indices")
    return k, offsets, indices
