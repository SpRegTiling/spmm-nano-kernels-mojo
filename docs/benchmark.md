# Reproduce the SpMM runs

Use [uv](https://docs.astral.sh/uv/) from the repository root. The lockfile pins the Mojo toolchain. The benchmark builds one native library per invocation and verifies each candidate against a CSR multiplication. It needs no C++ checkout or generated headers.

## First run

```sh
uv run --locked bench.py -o results/smoke.csv
```

Expect 24 rows with `correct` in the correctness column. The runner prints progress to stderr. Without `-o` it prints CSV to stdout. Pick a fresh output filename for each run.

## Paper workloads

| Preset | Inputs | Precision | Dense columns | Threads | Baselines in the original experiment |
|---|---|---|---|---|---|
| `dlmc` | [2,396 matrices](../data/filelists/dlmc_60_to_95.txt) | float32 | 32, 128, 256, 512 | 1 and 20 | MKL dense, MKL sparse, ASpT |
| `suitesparse` | [830 matrices](../data/filelists/suitesparse.txt) | float64 | 32, 128 | 20 | MKL sparse |

These presets reproduce the sparse register tiling part of the experiments. To recreate speedup plots, also measure the baselines from [spmm-nano-bench](https://github.com/LucasWilkinson/spmm-nano-bench) on the same machine and inputs. Use the best-only CSV with the original postprocessor. When reporting a result, include the CPU, affinity, precision, SIMD lanes, thread count, dispatcher and planner.

### DLMC, Figures 7–9

```sh
uv run --locked download_dlmc.py
uv run --locked bench.py --preset dlmc --mtx-range 0_2 -o results/dlmc-small.csv
```

This produces 16 results from the first two matrices. The range is zero-based and excludes its end. If the dataset is already installed, skip the download and set `-d` to the directory containing `dlmc/`. Both commands accept `-d`. The default installation is `../dlmc`.

### SuiteSparse

Supply Matrix Market files under `ROOT/suitesparse/NAME/NAME.mtx` following the [file list](../data/filelists/suitesparse.txt). For example, range `1_3` selects `nug08-3rd` and `jazz` and produces four results.

```sh
uv run --locked bench.py --preset suitesparse -d /path/to/ROOT --mtx-range 1_3 -o results/suite-small.csv
```

Use `--dtype float32 --bcols 128 --threads 20` for a single-precision comparison at width 128. The original SuiteSparse preset uses double precision.

### Full runs on Linux

For the paper timing protocol, use the GNU OpenMP runtime (`libgomp.so.1`). The Mojo runner calls it directly and joins workers after every multiply. The following example uses 20 physical cores on one socket. Check the CPU numbering on your system and adjust the affinity mask. Set `DATASET_DIR` to the directory containing the two dataset folders.

```sh
export DATASET_DIR=/path/to/ROOT
export OMP_PROC_BIND=close OMP_PLACES=cores OMP_DYNAMIC=FALSE
taskset -c 0-19 uv run --locked bench.py --preset dlmc --dispatcher openmp -o results/dlmc.csv
taskset -c 0-19 uv run --locked bench.py --preset suitesparse --dispatcher openmp -o results/suite.csv
```

The full runs produce 19,168 DLMC rows and 1,660 SuiteSparse rows. The default `--dispatcher auto` picks GNU OpenMP on Linux when available. The wrapper loads the runtime once before loading any Mojo kernels. This keeps OpenMP initialization consistent across builds and avoids extra synchronization cost observed on short multiplies. No manual preload is needed. Other systems use a Python thread pool, which synchronizes once per batch. Use `--dispatcher openmp` to require the native runtime. One worker always executes serially.

## How the benchmark selects a method

The [single-thread](../data/empirical_heuristic_single_threaded.json) and [multi-thread](../data/empirical_heuristic_multi_threaded.json) tables select methods by dense width and sparsity rounded to two decimals. [plans.py](../mojo_bench/plans.py) resolves their register shapes, mapping, loop order and flags. The default output is the fastest verified median for each matrix, width and thread count. Equivalent plans share a measurement.

For multithreaded runs, the wrapper times every candidate once. If two or more plans are within 10% of the fastest time, it measures them twice more, first in reverse order and then in the original order. It compares the median times again and gives plans still within 2% of the lead two more rounds when at least two qualify. This rechecks kernels, mappings, schedules and tile sizes without changing the candidate set. The reported row comes from the round with the middle wall time, so its CPU time and iteration count match that observation.

Single-thread runs and searches with only one candidate use one round. Explicit tile sizes and TLB budgets stay fixed during rechecks. Other choices, such as loop order, can still compete. The extra tuning time is outside the reported multiply time.

| Planner | Use | Tile sizing and work distribution |
|---|---|---|
| `paper` (default) | Reproduce the C++ choices | [Paper planner](../mojo_bench/paper/planner.py) with static M tiles and optional panel reordering |
| `contiguous` | Keep original row order | [Simplified sizing](../mojo_bench/tiling.py) and contiguous worker ranges, including the extra candidates below |
| `both` | Tune for this machine | Time the candidates from each planner, then choose the fastest |

For SuiteSparse tuning, add `--planner both` to the preset command. It spends more time searching and records the winning planner in each CSV row. Keep the default `--planner paper` for the original candidate set.

The `contiguous` search adds a few options to the original tables.

- Try four-row panels when two or four SIMD vectors cover all 32 columns. On AVX-512 this selects `M4N2_identity` for FP32 and `M4N4_identity` for FP64. Smaller panels give the scheduler finer choices for dividing work. With multiple threads the search tries both equal panel counts and work-balanced ranges.
- For multithreaded runs at 32 columns above 90% sparsity after rounding, also try `M8N2_orig_NKM_LB_SA`. The published balanced entries at this width all cap K for the TLB. Using the sparse cache estimate alone can avoid splitting a large reduction into many nearly empty blocks.
- For multithreaded FP64 runs above 90% sparsity with eight SIMD lanes, try a work-balanced two-row panel. `M2N4_identity` covers 32 columns in one pass and `M2N8_identity` covers 128 in two. With only three nonempty patterns, this can reduce the work spent checking empty patterns on very sparse inputs.

These candidates use the NKM loop order and sparse cache estimate. Explicit schedule, balancing, tile and TLB settings take precedence.

```sh
uv run --locked bench.py --mtx-range 0_1 --bcols 128 --threads 4 \
  --planner both --report-all -o results/plans.csv
```

Use `--report-all` to inspect each distinct candidate in the tables. Use `--all` to bypass the tables and report all kernels and both loop orders. Explicit policies and widths outside the tables also use both orders by default.

## Cache sizing and work distribution

- The paper planner follows the C++ `get_cache_dims_4` rounding, whole-panel padding and M-tile count adjustment. Its sparse cost model applies even to names without `SA`. The contiguous planner uses the `SA` flag to choose the sparse or dense model. The CSV records the effective `sparse_a` setting. Override it with `--sparse-a` or `--no-sparse-a`.
- With `LB`, the paper planner sorts panels by nonzero count, alternates cheap and expensive panels across M tiles, and stores each result in its original row. Without `LB` it assigns whole M tiles in row order. The contiguous planner divides rows by estimated work (nonzeros plus rows) with `LB`, or by panel count without it. Use `--load-balance` or `--no-load-balance` to override.
- `TLB64` and `TLB128` limit the K block using the full stride of B. At width 128 and 4,096 bytes per page, a 64-page budget covers 512 float32 rows or 256 float64 rows. The paper planner checks the whole-page count before applying the cap. Override with `--tlb-entries`, using zero to disable it. An explicit `--k-tile` replaces the cache and TLB estimates.
- On Linux the paper planner uses L2 per core, total L3 across sockets and 4,096-byte pages. The contiguous planner uses the shared cache of the first CPU in the affinity mask and the host page size. Apple Silicon uses performance-cluster L2 as the shared budget. Override with `--l2-bytes`, `--l3-bytes` and `--page-size`. If cache detection fails, the fallback is 512 KiB private and 8 MiB shared.

## Compare loop orders

```sh
uv run --locked bench.py -m data/random/random_95_768_768.mtx --bcols 128 --threads 1 \
  --all --schedule both --m-tile 64 --k-tile 256 --n-tile 64
```

The example runs three K blocks and two N tiles per M tile. Choose `KNM` for M → N → K, `NKM` for M → K → N, or `both` for both orders. M tiles round up to whole register panels. Zero spans the worker range, reduction or dense width. Boundary tiles can be smaller than the planned dimensions. See the [kernel guide](kernels.md#outer-tile-schedules) for direct Mojo calls.

## Dataset details

The downloader installs the Deep Learning Matrix Collection in `../dlmc`. It uses pinned snapshots of [Ratbuyer/dlmc](https://github.com/Ratbuyer/dlmc/tree/5b5130e62bf251be11bb7a394a8537085e5a47b3) and [CX9898/dlmc-dataset](https://github.com/CX9898/dlmc-dataset/tree/9e9a9d89fdbf44798f2dfac30eda9b144c4279a8). Allow about 450 MiB for the download and 1.8 GiB of disk space. The downloader checks a SHA-256 digest of all 3,846 matrix files and four metadata files. It verifies an existing installation and leaves it in place. Use `--archive PATH` with a local copy of either snapshot for offline installation.

## Other inputs

- Repeat `-m PATH` to run specific Matrix Market or DLMC SMTX matrices. Use `--filelist PATH -d ROOT` for a text file with one relative path per line.
- `--preset random -d ROOT` uses all 70 matrices in the original benchmark’s `bundled_datasets/random/`. Point `-d` at `bundled_datasets`. The default `smoke` preset includes six of them here.

## Mapping policies

Run the three saved ILP solutions on the same input.

```sh
uv run bench.py --mtx-range 0_1 --bcols 32 --all \
  --policy data/policies/mapping_9b680.txt \
  --policy data/policies/mapping_34108.txt \
  --policy data/policies/mapping_b7844.txt
```

Each file starts with the panel height and lists one entry per nonempty input mask, such as `3: [1, 2]`. Supplied policies replace the paper candidates. Use `--nr` to set the SIMD vectors per tile for these policies. The default is 2. The CSV records the file path and includes a digest of the full mapping in the method name.

### From Python

Run this example with `uv run python` from the project root. You can also pass the dictionary returned by `set_cover` or a callable such as `strategy.map_pattern`.

```python
from pathlib import Path
from mojo_bench import Policy, build, measure, read_matrix

mapping = {1: {1}, 2: {2}, 3: {1, 2}}
policy = Policy(2, mapping, nr=2)
matrix = read_matrix(Path("data/random/random_95_768_768.mtx"))
with build(policy) as lib:
    print(measure(lib, matrix, policy.name, n=32))
```

Use a panel height of 1 to 8 rows. Bit zero denotes the first row. Every nonempty mask maps to an integer or a list, tuple, or set of integers. Each occupied bit must occur in exactly one output mask. Additional bits indicate zero padding. A callable runs once per nonempty input during setup.

Python validates the mapping, derives the kernel masks, and writes the selected types and integer tables to a temporary Mojo module. Pass several policies to `build(*policies)` to compile them together. Reuse the resulting library across matrices and widths. Packing and multiplication run in Mojo. To [embed a policy directly](kernels.md#embed-an-explicit-mapping), print `policy.mojo_type()` and use the result as the type of a compile-time policy.

## Interpreting results

The benchmark uses the input’s sparsity pattern and generates values of the selected precision for A and B using `--seed`. It sorts Matrix Market coordinates, coalesces duplicates, and expands symmetric inputs. SMTX uses a comma-separated dimension header, CSR row offsets, and zero-based column indices.

Mojo checks results against an independent CSR loop before and after timing. Compilation, parsing, packing, checking, and warmup are excluded. The default is seven samples of calibrated batches targeting five milliseconds. Change these with `--samples` and `--batch-ms`.

| CSV field | Meaning |
| --- | --- |
| `timing_rounds` | Number of measurement rounds for this candidate (1, 3 or 5). `samples` is the number of batches per round. |
| `time median` | Wall time in microseconds per multiply, including amortized worker submission and synchronization |
| `time cpu median` | Combined process CPU time in microseconds per multiply |
| `gflops_per_second` | Effective throughput based on twice the number of nonzeros times N, using wall time |
| `numThreads` / `workers` | Requested threads and worker count, capped by row-panel count. OpenMP reports the actual team size |
| `planner` | Winning or reported planning algorithm |
| `dispatcher` | Worker runtime used for measurement, either serial, openmp or python |
| `dtype` | Precision compiled for this sweep, either float32 or float64 |
| `schedule` | Chosen outer schedule, also included in the method name |
| `m_tile` / `k_tile` / `n_tile` | M panel-aligned block size (0 spans each worker), K block size and N block width. Boundary tiles may be smaller |
| `load_balance` / `sparse_a` | Worker partitioning and memory model flags |
| `tlb_entries` / `page_size` | Page budget (0 disables compensation) and bytes per page |
| `l2_bytes` / `l3_bytes` | Private and shared cache capacities used for planning |
| `required_storage` | Bytes used by packed counts, columns, and values |
| `lanes` | Number of values of the selected precision in one native SIMD vector |
| `correct` | Outcome of the CSR checks |
