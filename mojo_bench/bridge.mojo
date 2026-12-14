"""Native benchmark boundary. Python owns each handle until destroy_case()."""

from std.ffi import external_call
from std.memory.alloc import unsafe_alloc
from std.sys import is_defined, simd_width_of
from selection import Matrix, Policies, Registers, dtype
from spmm import KNM, NKM, Packed, partition_rows

comptime Value = Scalar[dtype]
comptime lanes = simd_width_of[dtype]()
comptime double_precision = dtype == DType.float64
comptime IndexPtr = Pointer[UInt32, MutAnyOrigin]


@fieldwise_init
struct Case(Movable):
    var a: Matrix
    var b: List[Value]
    var c: List[Value]
    var reference: List[Value]
    var cuts: List[Int]
    var n: Int
    var schedule: Int
    var mc: Int
    var nc: Int
    var team_size: Int


comptime Handle = Pointer[Case, MutUntrackedOrigin]


def pack(
    method: Int,
    k: Int,
    offsets: List[Int],
    indices: List[Int],
    values: List[Value],
    kc: Int,
    workers: Int,
    balance: Bool,
    mut cuts: List[Int],
    boundaries: IndexPtr,
    permutation: IndexPtr,
    paper: Bool,
) raises -> Matrix:
    comptime for i in range(len(Policies)):
        comptime T = Packed[Policies[i], Registers[i], dtype]
        if method == i:
            var order = List[Int]()
            if paper:
                for w in range(workers + 1):
                    cuts.append(Int(boundaries[unsafe_offset=w]))
                if balance:
                    var count = (len(offsets) - 1 + T.mr - 1) // T.mr
                    for slot in range(count):
                        order.append(Int(permutation[unsafe_offset=slot]))
            else:
                cuts = partition_rows(offsets, T.mr, workers, balance)
            return Matrix(
                T(k, offsets, indices, values, k_tile=kc, order=order^)
            )
    raise Error("Unknown kernel")


@export
def make_case(
    method: Int,
    m: Int,
    k: Int,
    n: Int,
    nnz: Int,
    offsets: IndexPtr,
    indices: IndexPtr,
    kc: Int,
    seed: UInt64,
    schedule: Int,
    mc: Int,
    nc: Int,
    workers: Int,
    balance: Int,
    boundaries: IndexPtr,
    permutation: IndexPtr,
    paper: Int,
) abi("C") -> Int:
    if (schedule != KNM and schedule != NKM) or mc < 0 or nc < 0:
        return 0
    var rows = List[Int](capacity=m + 1)
    var cols = List[Int](capacity=nnz)
    var values = List[Value](capacity=nnz)
    var b = List[Value](capacity=k * n)
    var state = seed
    for i in range(m + 1):
        rows.append(Int(offsets[unsafe_offset=i]))
    # Like SPMM_demo, use the input's sparsity pattern, replacing numeric
    # entries with reproducible positive values to avoid cancellation.
    for i in range(nnz + k * n):
        state = state * 6364136223846793005 + 1
        var x = Value(state >> 40) / 16777216.0
        if i < nnz:
            cols.append(Int(indices[unsafe_offset=i]))
            values.append(x)
        else:
            b.append(x)

    try:
        var cuts = List[Int]()
        var a = pack(
            method,
            k,
            rows,
            cols,
            values,
            kc,
            workers,
            balance != 0,
            cuts,
            boundaries,
            permutation,
            paper != 0,
        )
        var ref_c = List[Value](length=m * n, fill=0)
        for r in range(m):
            for p in range(rows[r], rows[r + 1]):
                for j in range(n):
                    ref_c[r * n + j] += values[p] * b[cols[p] * n + j]
        var ptr = unsafe_alloc[Case](1)
        ptr.unsafe_write(
            Case(
                a^,
                b^,
                List[Value](length=m * n, fill=-1),
                ref_c^,
                cuts^,
                n,
                schedule,
                mc,
                nc,
                workers,
            )
        )
        return Int(ptr)
    except:
        return 0


@export
def run_case(ptr: Handle, worker: Int, workers: Int, iterations: Int) abi("C"):
    ref job = ptr[]
    comptime for i in range(len(Policies)):
        comptime T = Packed[Policies[i], Registers[i], dtype]
        if job.a.isa[T]():
            ref a = job.a[T]
            # Ranges are precomputed. A smaller native team can combine them.
            var ranges = len(job.cuts) - 1
            var start = job.cuts[worker * ranges // workers]
            var end = job.cuts[(worker + 1) * ranges // workers]
            var c = job.c.unsafe_ptr()
            # Resolve the schedule once, outside both the repetitions and tile loops.
            comptime for order in range(2):
                if job.schedule == order:
                    for _ in range(iterations):
                        a._multiply_rows[order](
                            job.b, c, job.n, start, end, job.mc, job.nc
                        )
            return


# The GNU OpenMP runtime calls this once on each native worker. All ranges
# are disjoint, including when the runtime supplies a smaller team.
def _worker(ptr: Handle) abi("C"):
    var index = Int(external_call["omp_get_thread_num", Int32]())
    var count = Int(external_call["omp_get_num_threads", Int32]())
    if index == 0 and ptr[].team_size != count:
        ptr[].team_size = count
    run_case(ptr, index, count, 1)


@export
def run_parallel(ptr: Handle, workers: Int, iterations: Int) abi("C") -> Int:
    # Join after each multiply, just like the reference parallel-for loop.
    comptime if is_defined["OPENMP"]():
        for _ in range(iterations):
            external_call["GOMP_parallel", NoneType](
                _worker, ptr, UInt32(workers), UInt32(0)
            )
        return ptr[].team_size
    else:
        return 0


@export
def check_case(ptr: Handle) abi("C") -> Int:
    ref job = ptr[]
    comptime absolute = Value(1e-10 if double_precision else 1e-5)
    comptime relative = Value(1e-10 if double_precision else 1e-4)
    for i in range(len(job.c)):
        var expected = job.reference[i]
        if not (
            abs(job.c[i] - expected) <= absolute + relative * abs(expected)
        ):
            return -1
    comptime for i in range(len(Policies)):
        comptime T = Packed[Policies[i], Registers[i], dtype]
        if job.a.isa[T]():
            return job.a[T].storage_bytes()
    return -1


@export
def vector_lanes() abi("C") -> Int:
    return lanes


@export
def destroy_case(ptr: Handle) abi("C"):
    ptr.unsafe_deinit_pointee()
    ptr.unsafe_free()
