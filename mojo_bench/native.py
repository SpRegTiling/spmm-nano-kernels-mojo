"""Build once per sweep. ctypes releases the GIL for each native call."""

import ctypes as ct
import shutil
import subprocess
import sys
import tempfile
from array import array
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns

from .paper.planner import panel_order, static_cuts
from .policies import write_selection
from .tiling import PLANNERS

PRECISIONS = {"float32": 4, "float64": 8}
DISPATCHERS = ("auto", "openmp", "python")
ROOT = Path(__file__).resolve().parents[1]
# Match the schedule constants in spmm.mojo.
SCHEDULES = ("KNM", "NKM")
# Same order as the specializations in paper/selection.mojo.
METHODS = (
    "M4N4_identity",
    "M4N4_orig",
    "M8N2_orig",
    "M8N2_alt",
    "M8N3_orig",
    "M4N2_identity",
    "M2N4_identity",
    "M2N8_identity",
)


@lru_cache(maxsize=1)
def _openmp_runtime():
    # Load GNU OpenMP independently before the Mojo library. Letting the
    # dynamic loader bring it in with the kernels can slow small parallel calls.
    return ct.CDLL("libgomp.so.1")


def _dispatcher(requested):
    """The GNU OpenMP ABI is optional, so a checkout also runs on macOS."""
    if requested not in DISPATCHERS:
        raise ValueError(f"unknown dispatcher {requested!r}")
    if requested == "python":
        return "python"
    if sys.platform == "linux":
        try:
            _openmp_runtime()
        except OSError:
            if requested == "openmp":
                raise RuntimeError("could not load GNU OpenMP (libgomp.so.1)")
            return "python"
        return "openmp"
    if requested == "openmp":
        raise RuntimeError("--dispatcher openmp requires GNU libgomp.so.1 on Linux")
    return "python"


@contextmanager
def build(*policies, dispatcher="auto", dtype="float32"):
    """Compile the supplied policies together, or use the paper defaults."""
    methods = tuple(p.name for p in policies) or METHODS
    if len(set(methods)) != len(methods):
        raise ValueError("duplicate policy and register count")
    compiler = shutil.which("mojo")
    if not compiler:
        raise RuntimeError("Run via uv run bench.py to install Mojo 1.2.0")
    if dtype not in PRECISIONS:
        raise ValueError(f"unknown scalar type {dtype!r}")
    defines = ["-DSPMM_FP64"] if dtype == "float64" else []
    dispatcher = _dispatcher(dispatcher)
    link = ["-DOPENMP", "-Xlinker", "-l:libgomp.so.1"] if dispatcher == "openmp" else []
    kernels = ROOT / "mojo"
    print(f"Compiling {kernels} with {compiler}", file=sys.stderr)
    with tempfile.TemporaryDirectory() as temp:
        selection = Path(__file__).parent / "paper"
        if policies:
            selection = Path(temp)
            write_selection(selection, policies)
        target = Path(temp) / ("spmm.dylib" if sys.platform == "darwin" else "spmm.so")
        subprocess.run(
            [
                compiler,
                "build",
                "-O3",
                *defines,
                *link,
                "--emit",
                "shared-lib",
                "-I",
                kernels,
                "-I",
                selection,
                Path(__file__).with_name("bridge.mojo"),
                "-o",
                target,
            ],
            check=True,
        )
        lib = ct.CDLL(str(target))
        integer, ptr = ct.c_ssize_t, ct.c_void_p
        lib.make_case.argtypes = (
            [integer] * 5
            + [ptr, ptr, integer, ct.c_uint64]
            + [integer] * 5
            + [ptr, ptr, integer]
        )
        lib.make_case.restype = ptr
        lib.run_case.argtypes = [ptr, integer, integer, integer]
        lib.run_case.restype = None
        lib.run_parallel.argtypes = [ptr, integer, integer]
        lib.run_parallel.restype = integer
        lib.dispatcher = dispatcher
        lib.dtype = dtype
        lib.itemsize = PRECISIONS[dtype]
        lib.check_case.argtypes = [ptr]
        lib.check_case.restype = integer
        lib.destroy_case.argtypes = [ptr]
        lib.destroy_case.restype = None
        lib.vector_lanes.argtypes = []
        lib.vector_lanes.restype = integer
        lib.methods = methods
        yield lib


@contextmanager
def _runner(lib, handle, workers, dispatcher):
    """Bind a batch function before timing. Each call returns the team size."""
    if dispatcher == "serial":

        def serial(reps):
            lib.run_case(handle, 0, 1, reps)
            return 1

        yield serial
    elif dispatcher == "openmp":
        yield lambda reps: lib.run_parallel(handle, workers, reps)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:

            def threaded(reps):
                jobs = [
                    pool.submit(lib.run_case, handle, i, workers, reps)
                    for i in range(workers)
                ]
                for job in jobs:
                    job.result()
                return workers

            yield threaded


def measure(
    lib,
    matrix,
    method,
    n,
    threads=1,
    *,
    seed=42,
    schedule="NKM",
    planner="contiguous",
    load_balance=False,
    m_tile=0,
    k_tile=0,
    n_tile=0,
    samples=7,
    target_ms=5,
):
    """Time one method on the structural CSR returned by read_matrix."""
    if planner not in PLANNERS:
        raise ValueError(f"unknown planner {planner!r}")
    if schedule not in SCHEDULES:
        raise ValueError(f"unknown outer schedule {schedule!r}")
    if (
        min(n, threads, samples, target_ms) < 1
        or any(not 0 <= tile < 2**32 for tile in (m_tile, k_tile, n_tile))
        or not 0 <= seed < 2**64
    ):
        raise ValueError("invalid measurement parameters")
    k, offsets, indices = matrix
    m = len(offsets) - 1
    if max(m, k) * n > sys.maxsize // lib.itemsize:
        raise ValueError("dense operand too large")
    mr = int(method[1])
    workers = min(threads, (m + mr - 1) // mr)
    mc = ((m_tile + mr - 1) // mr) * mr if m_tile else 0
    kc, nc = min(k_tile or k, k), n_tile or n
    paper = planner == "paper"
    boundaries = array("I")
    order = array("I")
    if paper:
        if not mc:
            mc = (m + workers * mr - 1) // (workers * mr) * mr
        boundaries = array("I", static_cuts(m, mc, workers))
        if load_balance:
            order = array("I", panel_order(offsets, mr, mc))
    handle = lib.make_case(
        lib.methods.index(method),
        m,
        k,
        n,
        len(indices),
        offsets.buffer_info()[0],
        indices.buffer_info()[0],
        kc,
        seed,
        SCHEDULES.index(schedule),
        mc,
        nc,
        workers,
        int(load_balance),
        boundaries.buffer_info()[0],
        order.buffer_info()[0],
        int(paper),
    )
    if not handle:
        raise ValueError(f"Mojo could not pack {method}")
    dispatcher = "serial" if workers == 1 else lib.dispatcher
    team_size = workers
    try:
        with _runner(lib, handle, workers, dispatcher) as run:

            def batch(reps):
                nonlocal team_size
                start_cpu = process_time_ns()
                start = perf_counter_ns()
                team_size = run(reps)
                wall = perf_counter_ns() - start
                cpu = process_time_ns() - start_cpu
                return wall / reps / 1000, cpu / reps / 1000

            batch(1)
            storage = lib.check_case(handle)
            if storage < 0:
                raise ArithmeticError(f"{method} failed the independent CSR reference")
            reps = 1
            while reps < 65536 and batch(reps)[0] * reps < target_ms * 500:
                reps *= 2
            wall, cpu = zip(*(batch(reps) for _ in range(samples)))
            if lib.check_case(handle) < 0:
                raise ArithmeticError(f"{method} failed after timing")
            return {
                "time median": median(wall),
                "time cpu median": median(cpu),
                "required_storage": storage,
                "schedule": schedule,
                "load_balance": load_balance,
                "m_tile": mc,
                "k_tile": kc,
                "n_tile": nc,
                "iterations": reps,
                "workers": team_size,
                "dispatcher": dispatcher,
                "dtype": lib.dtype,
                "planner": planner,
                "correct": "correct",
            }
    finally:
        lib.destroy_case(handle)
