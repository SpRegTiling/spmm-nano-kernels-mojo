# SpMM nano-kernels in Mojo

Multiply a sparse matrix by a dense matrix on the CPU. Mojo packs the sparse matrix once and specializes the inner loops for the row patterns it will encounter. Python runs experiments, checks each result against a reference, and writes CSV files.

## Try it

Run these commands from the repository root with [uv](https://docs.astral.sh/uv/). The first run installs the pinned Python and Mojo toolchain. Everything needed for the example and the benchmark is in this checkout.

```sh
uv run mojo run -I mojo examples/pack_once.mojo
uv run bench.py -o results/smoke.csv
```

The [example](examples/pack_once.mojo) multiplies the same sparse matrix by two vectors. It prints `[7.0, 6.0]` and `[16.0, 15.0]`. The benchmark runs six bundled matrices at four dense widths and writes 24 verified rows. Choose a new filename for each run.

## Use the kernels

```mojo
from patterns import Split8
from spmm import Packed

def main() raises:
    # A = [[1, 0, 2], [0, 3, 0]]
    var a = Packed[Split8](3, [0, 2, 3], [0, 2, 1], [1, 2, 3])
    var c: List[Float32] = [0, 0]
    a.multiply([1, 2, 3], c, 1)
    print(c)
```

The three modules in [mojo/](mojo/) work independently of the Python benchmark. The [kernel guide](docs/kernels.md) covers CSR input, accumulation, bias, clamping, and compile-time mapping policies.

## Run the paper workloads

```sh
uv run download_dlmc.py
uv run bench.py --preset dlmc --mtx-range 0_10 --threads 1_20 -o results/dlmc.csv
```

This runs the first ten matrices in the Figures 7–9 file list. Omit `--mtx-range` to run all 2,396. The [benchmark guide](docs/benchmark.md) explains how to use a local dataset, interpret timings, and compare [saved ILP solutions](data/policies/) or Python mapping dictionaries.

The current implementation measures float32 kernels with static row partitioning and optional K blocking. Use [spmm-nano-bench](https://github.com/LucasWilkinson/spmm-nano-bench) for the original MKL and ASpT comparisons and [spmm-nano-kernels](https://github.com/LucasWilkinson/spmm-nano-kernels) for the C++ executor with load balancing, loop schedules, and automatic cache tiling. The Mojo timings alone cannot reproduce the paper’s speedup plots.

## Run the tests

```sh
uv run mojo run -I mojo tests/test_spmm.mojo
uv run python -m unittest discover -s tests
```
