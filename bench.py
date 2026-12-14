"""Benchmark sparse × dense multiplication with Mojo CPU kernels."""

import argparse
import csv
import os
import sys
from contextlib import nullcontext
from pathlib import Path

from mojo_bench import (
    Cache,
    Policy,
    build,
    host_cache,
    measure,
    read_matrix,
)
from mojo_bench.native import DISPATCHERS, PRECISIONS, ROOT, SCHEDULES
from mojo_bench.plans import candidates as candidates
from mojo_bench.plans import heuristic as heuristic
from mojo_bench.tiling import PLANNERS

PAPER_WIDTHS = (32, 128, 256, 512)
PRESETS = {
    "smoke": "random_sweep_select.txt",
    "dlmc": "dlmc_60_to_95.txt",
    "random": "random_sweep_30_100.txt",
    "suitesparse": "suitesparse.txt",
}


def numbers(value):
    result = tuple(int(x) for x in value.replace(",", "_").split("_"))
    if any(x < 1 for x in result) or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError(
            "expected distinct positive integers separated by _"
        )
    return result


def bounds(value):
    start, end = map(int, value.split("_"))
    if not 0 <= start < end:
        raise argparse.ArgumentTypeError(
            "expected a zero-based START_END with START < END"
        )
    return slice(start, end)


def matrices(args):
    if args.matrix:
        paths = args.matrix
        base = args.dataset or Path.cwd()
    else:
        listing = args.filelist or ROOT / "data/filelists" / PRESETS[args.preset]
        paths = [Path(x.strip()) for x in listing.read_text().splitlines() if x.strip()]
        if args.dataset:
            base = args.dataset
        elif args.preset == "dlmc":
            base = Path(os.environ.get("DATASET_DIR", ROOT.parent))
        elif args.preset in ("random", "suitesparse") or args.filelist:
            base = Path(
                os.environ.get(
                    "DATASET_DIR", listing.parent if args.filelist else ROOT / "data"
                )
            )
        else:
            base = ROOT / "data"
    selected = [(base / path).resolve() for path in paths[args.mtx_range]]
    if not selected:
        raise ValueError("no matrices selected")
    for path in selected:
        if not path.is_file():
            if args.preset == "dlmc":
                raise FileNotFoundError(
                    f"Missing {path}. Run uv run download_dlmc.py -d {base} "
                    "or set -d to the directory containing dlmc/."
                )
            raise FileNotFoundError(
                f"Missing {path}. Set -d to the dataset root containing the listed paths."
            )
    return selected


def measure_plans(plans, run, *, recheck):
    """Compare complete plans, keeping the middle observation of each finalist."""
    trials = [[run(plan)] for plan in plans]

    def middle(i):
        # Keep CPU time and iteration count paired with the measured wall time.
        samples = sorted(trials[i], key=lambda row: row["time median"])
        return samples[len(samples) // 2]

    if recheck and len(plans) > 1:
        # One noisy pass can mask a good kernel even when every plan has the
        # same K tile. Spend the last two rounds only on a much closer race.
        for margin in (0.10, 0.02):
            times = [middle(i)["time median"] for i in range(len(plans))]
            limit = (1 + margin) * min(times)
            close = [i for i, time in enumerate(times) if time <= limit]
            if len(close) < 2:
                break
            for order in (reversed(close), close):
                for i in order:
                    trials[i].append(run(plans[i]))

    return [dict(middle(i), timing_rounds=len(t)) for i, t in enumerate(trials)]


def sweep(args, lib, path):
    matrix = read_matrix(path)
    k, offsets, indices = matrix
    m, nnz = len(offsets) - 1, len(indices)
    policy_paths = dict(zip(lib.methods, args.policy or ()))
    for n in args.bcols:
        for threads in args.threads:
            plans = [
                plan
                for planner, cache in args.caches.items()
                for plan in candidates(
                    m,
                    k,
                    n,
                    nnz,
                    threads,
                    lib.vector_lanes(),
                    planner=planner,
                    itemsize=lib.itemsize,
                    cache=cache,
                    methods=lib.methods if args.all or policy_paths else None,
                    schedule=args.schedule,
                    m_tile=args.m_tile,
                    k_tile=args.k_tile,
                    n_tile=args.n_tile,
                    load_balance=args.load_balance,
                    sparse_a=args.sparse_a,
                    tlb_entries=args.tlb_entries,
                )
            ]

            def run(plan):
                return measure(
                    lib,
                    matrix,
                    n=n,
                    threads=threads,
                    **plan.measure_args(),
                    seed=args.seed,
                    samples=args.samples,
                    target_ms=args.batch_ms,
                )

            results = measure_plans(plans, run, recheck=threads > 1)
            rows = []
            for plan, result in zip(plans, results):
                cache = args.caches[plan.planner]
                if policy_paths:
                    result["policy"] = policy_paths[plan.method]
                rows.append(
                    dict(
                        name=f"Mojo_{plan.name}",
                        matrixPath=str(path),
                        m=m,
                        k=k,
                        n=n,
                        nnz=nnz,
                        numThreads=threads,
                        **result,
                        gflops_per_second=2 * nnz * n / result["time median"] / 1000,
                        sparse_a=plan.sparse_model,
                        tlb_entries=plan.tlb_entries,
                        l2_bytes=cache.l2,
                        l3_bytes=cache.l3,
                        page_size=cache.page_size,
                        config=(
                            f"schedule={plan.schedule},m_tile={result['m_tile']},"
                            f"k_tile={result['k_tile']},n_tile={result['n_tile']}"
                        ),
                        seed=args.seed,
                        samples=args.samples,
                        lanes=lib.vector_lanes(),
                    )
                )
            if args.all or args.report_all:
                yield from rows
            else:
                yield min(rows, key=lambda row: row["time median"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--preset",
        choices=PRESETS,
        default="smoke",
        help="choose a matrix list (default: six bundled smoke matrices)",
    )
    source.add_argument("-m", "--matrix", type=Path, action="append")
    source.add_argument("--filelist", type=Path)
    parser.add_argument(
        "-d",
        "--dataset",
        type=Path,
        help="root for relative matrix paths, e.g. the directory containing dlmc/",
    )
    parser.add_argument(
        "--mtx-range",
        "--mtx_range",
        type=bounds,
        default=slice(None),
        metavar="START_END",
        help="zero-based slice, excluding END",
    )
    parser.add_argument("--bcols", type=numbers, help="e.g. 32_128_256_512")
    parser.add_argument("--threads", type=numbers, help="e.g. 1_20")
    parser.add_argument(
        "--dtype",
        choices=PRECISIONS,
        help="float64 for SuiteSparse, float32 for other presets",
    )
    reporting = parser.add_mutually_exclusive_group()
    reporting.add_argument(
        "--report-all",
        action="store_true",
        help="report all distinct candidates selected by the heuristic",
    )
    reporting.add_argument(
        "--all",
        action="store_true",
        help="bypass the heuristic tables and report all kernels and schedules",
    )
    parser.add_argument(
        "--planner",
        choices=(*PLANNERS, "both"),
        default="paper",
        help="paper reproduces the C++ planner (default), contiguous keeps row order, both times both",
    )
    parser.add_argument(
        "--dispatcher",
        choices=DISPATCHERS,
        default="auto",
        help="auto uses GNU OpenMP on Linux when available, otherwise Python threads",
    )
    parser.add_argument(
        "--policy",
        type=Path,
        action="append",
        help="use a saved SOP mapping in place of the paper heuristic (repeatable)",
    )
    parser.add_argument(
        "--nr", type=int, help="SIMD vectors per tile for --policy (default 2)"
    )
    parser.add_argument("--samples", type=int, default=7)
    parser.add_argument("--batch-ms", type=int, default=5)
    parser.add_argument(
        "--schedule",
        choices=(*SCHEDULES, "both"),
        help="override paper schedules (outer to inner: KNM = M/N/K, NKM = M/K/N)",
    )
    tuning = parser.add_argument_group("cache tiling and worker partitioning")
    for axis in "mkn":
        tuning.add_argument(
            f"--{axis}-tile",
            type=int,
            help=f"override automatic {axis.upper()} tile size, 0 spans the dimension",
        )
    tuning.add_argument(
        "--load-balance",
        action=argparse.BooleanOptionalAction,
        help="enable or disable the selected planner’s load balancing",
    )
    tuning.add_argument(
        "--sparse-a",
        action=argparse.BooleanOptionalAction,
        help="use sparse A footprint in cache sizing",
    )
    tuning.add_argument(
        "--tlb-entries",
        type=int,
        help="override heuristic page budget, 0 disables the cap",
    )
    tuning.add_argument("--page-size", type=int, help="override TLB page size in bytes")
    tuning.add_argument("--l2-bytes", type=int, help="override private cache budget")
    tuning.add_argument("--l3-bytes", type=int, help="override shared cache budget")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "-o", "--output", type=Path, help="new CSV file, default stdout"
    )
    args = parser.parse_args()
    planners = PLANNERS if args.planner == "both" else (args.planner,)
    args.caches = {}
    for planner in planners:
        detected = host_cache(planner)
        args.caches[planner] = Cache(
            detected.l2 if args.l2_bytes is None else args.l2_bytes,
            detected.l3 if args.l3_bytes is None else args.l3_bytes,
            detected.page_size if args.page_size is None else args.page_size,
        )
    if any(min(c) < 1 for c in args.caches.values()) or (args.tlb_entries or 0) < 0:
        parser.error(
            "cache sizes and page size must be positive and TLB entries nonnegative"
        )
    if args.k_tile is not None and args.tlb_entries:
        parser.error("choose an explicit --k-tile or an automatic --tlb-entries budget")
    args.bcols = args.bcols or (
        (32, 128) if args.preset == "suitesparse" else PAPER_WIDTHS
    )
    default_threads = {"dlmc": (1, 20), "suitesparse": (20,)}
    args.threads = args.threads or default_threads.get(args.preset, (1,))
    args.dtype = args.dtype or (
        "float64" if args.preset == "suitesparse" else "float32"
    )
    if (
        min(args.samples, args.batch_ms) < 1
        or any(
            tile is not None and not 0 <= tile < 2**32
            for tile in (args.m_tile, args.k_tile, args.n_tile)
        )
        or not 0 <= args.seed < 2**64
    ):
        parser.error(
            "need positive samples and batch-ms, unsigned 32-bit tile sizes and unsigned 64-bit seed"
        )
    if max(args.bcols + args.threads) > 2**31 - 1:
        parser.error("width or thread count out of range")
    if args.nr is not None and not args.policy:
        parser.error("--nr requires --policy")
    policies = [
        Policy.from_file(path, nr=2 if args.nr is None else args.nr)
        for path in args.policy or ()
    ]
    for path, policy in zip(args.policy or (), policies):
        print(f"{policy.name}  {path}", file=sys.stderr)
    paths = matrices(args)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists():
            raise FileExistsError(
                f"{args.output} already exists, choose another output"
            )
    with build(*policies, dispatcher=args.dispatcher, dtype=args.dtype) as lib, (
        args.output.open("x", newline="") if args.output else nullcontext(sys.stdout)
    ) as out:
        writer = None
        for i, path in enumerate(paths, 1):
            print(f"[{i}/{len(paths)}] {path}", file=sys.stderr)
            for row in sweep(args, lib, path):
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                out.flush()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ArithmeticError, RuntimeError) as exc:
        sys.exit(str(exc))
