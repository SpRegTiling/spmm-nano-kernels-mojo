import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from bench import PAPER_WIDTHS, candidates, measure_plans
from mojo_bench import native
from mojo_bench import Cache, Policy, build, choose_tiles, measure, read_matrix
from mojo_bench.native import METHODS, ROOT, SCHEDULES
from mojo_bench.paper.planner import panel_order, static_cuts


class Dispatcher(unittest.TestCase):
    def setUp(self):
        native._openmp_runtime.cache_clear()
        self.addCleanup(native._openmp_runtime.cache_clear)

    @patch.object(sys, "platform", "linux")
    @patch.object(native.ct, "CDLL")
    def test_explicit_runtime_once(self, load):
        self.assertEqual(native._dispatcher("python"), "python")
        load.assert_not_called()
        self.assertEqual(native._dispatcher("auto"), "openmp")
        self.assertEqual(native._dispatcher("openmp"), "openmp")
        load.assert_called_once_with("libgomp.so.1")

    @patch.object(sys, "platform", "linux")
    @patch.object(native.ct, "CDLL", side_effect=OSError("missing runtime"))
    def test_optional_runtime(self, load):
        self.assertEqual(native._dispatcher("auto"), "python")
        with self.assertRaisesRegex(RuntimeError, "libgomp"):
            native._dispatcher("openmp")

    @patch.object(sys, "platform", "darwin")
    @patch.object(native.ct, "CDLL")
    def test_non_linux(self, load):
        self.assertEqual(native._dispatcher("auto"), "python")
        with self.assertRaises(RuntimeError):
            native._dispatcher("openmp")
        load.assert_not_called()


class Selection(unittest.TestCase):
    def setUp(self):
        plans = candidates(
            512, 2048, 512, 256402, 20, 16, cache=Cache(2 << 20, 120 << 20, 4096)
        )
        self.sizes = {p.tiles.k_tile: p for p in plans}

    def test_recheck_close_k_choices(self):
        plans = [self.sizes[k] for k in (256, 128, 2048)]
        # The initial pass favors 256, but two more trials favor 128.
        times = iter([100, 104, 120, 98, 107, 108, 99])
        calls = []

        def run(plan):
            calls.append(plan.tiles.k_tile)
            return {"time median": next(times), "iterations": len(calls)}

        rows = measure_plans(plans, run, recheck=True)
        self.assertEqual(calls, [256, 128, 2048, 128, 256, 256, 128])
        self.assertEqual([r["time median"] for r in rows], [107, 99, 120])
        self.assertEqual([r["iterations"] for r in rows], [5, 7, 3])
        self.assertEqual([r["timing_rounds"] for r in rows], [3, 3, 1])

    def test_same_k_different_kernels(self):
        plans = candidates(
            512,
            512,
            32,
            26214,
            20,
            16,
            k_tile=512,
            methods=("M8N2_alt", "M4N2_identity"),
            schedule="NKM",
            cache=Cache(2 << 20, 120 << 20),
        )
        self.assertEqual([p.tiles.k_tile for p in plans], [512, 512])
        # A six percent gap can be timing noise. The second kernel wins the repeats.
        times = iter([100, 106, 95, 107, 108, 96])
        rows = measure_plans(
            plans, lambda p: {"time median": next(times)}, recheck=True
        )
        self.assertEqual([r["time median"] for r in rows], [107, 96])
        self.assertEqual([r["timing_rounds"] for r in rows], [3, 3])

    def test_close_schedules_get_five_rounds(self):
        plans = candidates(
            512,
            512,
            128,
            26214,
            20,
            16,
            methods=("M4N4_identity",),
            schedule="both",
            tlb_entries=64,
            cache=Cache(2 << 20, 120 << 20),
        )
        self.assertEqual({p.schedule for p in plans}, {"KNM", "NKM"})
        self.assertEqual(len({p.tiles for p in plans}), 1)
        times = iter([100, 101, 99, 101, 102, 100, 98, 104, 105, 97])
        rows = measure_plans(
            plans, lambda p: {"time median": next(times)}, recheck=True
        )
        self.assertEqual([r["time median"] for r in rows], [102, 99])
        self.assertEqual([r["timing_rounds"] for r in rows], [5, 5])

    def test_only_finalists_get_two_more_rounds(self):
        plans = [self.sizes[k] for k in (128, 256, 2048)]
        times = iter([100, 101, 109, 108, 100, 101, 102, 99, 109, 100, 102, 103, 98])
        rows = measure_plans(
            plans, lambda p: {"time median": next(times)}, recheck=True
        )
        self.assertEqual([r["timing_rounds"] for r in rows], [5, 5, 3])

    def test_single_pass_for_serial_or_clear_winner(self):
        for sizes, times, refine in [
            ((128, 256), (100, 101), False),
            ((128, 256), (100, 111), True),
            ((128,), (100,), True),
        ]:
            values = iter(times)
            rows = measure_plans(
                [self.sizes[k] for k in sizes],
                lambda p: {"time median": next(values)},
                recheck=refine,
            )
            self.assertTrue(all(r["timing_rounds"] == 1 for r in rows))


class Inputs(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def test_symmetric_pattern(self):
        path = self.root / "matrix.mtx"
        path.write_text(
            "%%MatrixMarket matrix coordinate pattern symmetric\n% comment\n3 3 3\n3 1\n1 1\n2 1\n"
        )
        k, offsets, cols = read_matrix(path)
        self.assertEqual(
            (k, list(offsets), list(cols)), (3, [0, 3, 4, 5], [0, 1, 2, 0, 0])
        )

    def test_reject_bad_csr(self):
        path = self.root / "bad.smtx"
        for row in ("1 1", "0 2", "1"):
            path.write_text(f"1,2,2\n0 2\n{row}\n")
            with self.assertRaises(ValueError):
                read_matrix(path)

    def test_heuristic(self):
        cache = Cache(2 << 20, 60 << 20, 4096)
        dims = (512, 4096, 128, 629146, 20, 16)
        plans = candidates(*dims, cache=cache)
        self.assertEqual({p.schedule for p in plans}, set(SCHEDULES))
        self.assertTrue(any(p.load_balance and p.sparse_a for p in plans))
        self.assertTrue(any(not p.load_balance and not p.sparse_a for p in plans))
        self.assertEqual(
            {(p.tlb_entries, p.tiles.k_tile) for p in plans if p.tlb_entries},
            {(64, 512), (128, 1024)},
        )
        forced = candidates(
            *dims,
            schedule="both",
            k_tile=37,
            m_tile=23,
            n_tile=7,
            load_balance=False,
            sparse_a=False,
        )
        self.assertEqual(len(forced), 2)
        for plan in forced:
            self.assertEqual(plan.tiles, (24, 37, 7))
            self.assertEqual(plan.tlb_entries, 0)
            self.assertFalse(plan.load_balance)
            self.assertFalse(plan.sparse_a)
        for sparsity in (0.65, 0.75, 0.85, 0.95):
            for n in PAPER_WIDTHS:
                for threads in (1, 20):
                    nnz = int(512 * 8192 * (1 - sparsity))
                    plans = candidates(512, 8192, n, nnz, threads, 16, cache=cache)
                    self.assertTrue(plans)
                    # The paper can reorder panels even for a single worker.
                    keys = {
                        (p.method, p.schedule, p.tiles, p.load_balance) for p in plans
                    }
                    self.assertEqual(len(plans), len(keys))
                    for plan in plans:
                        self.assertIn(plan.method, METHODS)
                        self.assertIn(plan.schedule, SCHEDULES)
                        self.assertLessEqual(plan.tiles.k_tile, 8192)

    def test_contiguous_sparse_width_32(self):
        cache = Cache(2 << 20, 60 << 20, 4096)
        dims = (20896, 20896, 32, 191368, 20, 8)

        def plans(args=dims, **overrides):
            return candidates(*args, cache=cache, itemsize=8, **overrides)

        paper = plans()
        trial = plans(planner="contiguous")
        extra = "M8N2_orig_NKM_LB_SA"
        self.assertEqual(
            {p.name for p in trial} - {p.name for p in paper},
            {
                extra,
                "M4N4_identity_NKM_SA",
                "M4N4_identity_NKM_LB_SA",
                "M2N4_identity_NKM_LB_SA",
            },
        )
        balanced = [p for p in trial if p.load_balance and p.method.startswith("M8")]
        self.assertEqual(
            {p.tlb_entries: p.tiles.k_tile for p in balanced},
            {0: 20896, 64: 1024, 128: 2048},
        )
        # Repeated searches must leave the cached paper tables untouched.
        self.assertEqual(plans(), paper)
        for args in (
            (20896, 20896, 32, 191368, 1, 8),
            (1000, 1000, 32, 100000, 20, 8),
        ):
            self.assertEqual(
                {
                    p.name
                    for p in plans(args, planner="contiguous")
                    if p.method.startswith("M8")
                },
                {p.name for p in plans(args)},
            )
        custom = plans(planner="contiguous", methods=["M3N2_custom"])
        self.assertEqual({p.method for p in custom}, {"M3N2_custom"})
        for p in plans(planner="contiguous", tlb_entries=32, load_balance=False):
            self.assertFalse(p.load_balance)
            self.assertLessEqual(p.tiles.k_tile, 512)

    def test_two_row_candidates(self):
        def added(n, threads=20, lanes=8, itemsize=8, nnz=6000, **settings):
            dims = (1000, 1000, n, nnz, threads, lanes)
            cache = Cache(2 << 20, 60 << 20)
            return [
                p
                for p in candidates(
                    *dims,
                    cache=cache,
                    planner="contiguous",
                    itemsize=itemsize,
                    **settings,
                )
                if p.method.startswith("M2")
            ]

        for n, vectors in [(32, 4), (128, 8)]:
            (plan,) = added(n)
            self.assertEqual(plan.name, f"M2N{vectors}_identity_NKM_LB_SA")
            self.assertEqual(added(n, itemsize=4), [])
            self.assertEqual(added(n, lanes=4), [])
            self.assertEqual(added(n, threads=1), [])
            self.assertEqual(added(n, nnz=100000), [])
            self.assertEqual(added(n, methods=["M4N4_identity"]), [])
            (forced,) = added(n, schedule="KNM", k_tile=37, load_balance=False)
            self.assertEqual(forced.schedule, "KNM")
            self.assertFalse(forced.load_balance)
            self.assertEqual(forced.tiles.k_tile, 37)
        self.assertEqual(added(256), [])

    def test_width_32_full_register_tile(self):
        cache = Cache(2 << 20, 60 << 20)
        for lanes, itemsize in ((16, 4), (8, 8), (8, 4), (4, 4)):
            for threads in (1, 20):
                dims = (512, 512, 32, 62094, threads, lanes)
                paper = candidates(*dims, itemsize=itemsize, cache=cache)
                trial = candidates(
                    *dims, planner="contiguous", itemsize=itemsize, cache=cache
                )
                self.assertTrue(all(p.method.startswith("M8") for p in paper))
                extra = [p for p in trial if p.method.startswith("M4")]
                if lanes == 4:
                    self.assertEqual(extra, [])
                    continue
                self.assertEqual(len(extra), 1 if threads == 1 else 2)
                self.assertEqual(
                    {p.load_balance for p in extra},
                    {False} if threads == 1 else {False, True},
                )
                for p in extra:
                    self.assertEqual(p.method, f"M4N{32 // lanes}_identity")
                    self.assertIn(p.method, METHODS)
                    self.assertTrue(p.sparse_model)
                    self.assertEqual(p.schedule, "NKM")
                    self.assertEqual(p.tlb_entries, 0)

    def test_paper_reference_tiles(self):
        # FP32 outputs from get_cache_dims_4 on the AVX-512 reference host.
        cache = Cache(2 << 20, 120 << 20, 4096)
        cases = [
            # M, K, N, nnz, threads, Mr, Nr, pages
            ((27792, 27792, 128, 173796, 20, 4, 64, 0), (156, 27792, 128)),
            ((22835, 22835, 128, 676439, 20, 4, 64, 0), (144, 22835, 128)),
            ((33288, 512, 128, 5628498, 20, 4, 64, 128), (152, 512, 128)),
            ((27, 51, 128, 102, 20, 4, 64, 0), (4, 51, 64)),
            ((512, 4096, 32, 629146, 1, 8, 32, 64), (512, 2048, 32)),
            ((512, 4096, 256, 629146, 20, 8, 48, 0), (32, 2063, 288)),
            ((512, 16384, 512, 3000000, 20, 8, 48, 128), (32, 256, 528)),
            ((512, 16384, 128, 3000000, 20, 4, 64, 0), (28, 1850, 128)),
        ]
        for dims, expected in cases:
            with self.subTest(dims=dims):
                self.assertEqual(
                    choose_tiles(
                        *dims[:-1], tlb_entries=dims[-1], cache=cache, planner="paper"
                    ),
                    expected,
                )

    def test_double_reference_tiles(self):
        cache = Cache(2 << 20, 120 << 20, 4096)
        # The double kernel has half as many SIMD lanes on the same CPU.
        cases = [
            ((512, 4096, 32, 629146, 1, 8, 16, 64), (512, 1024, 32)),
            ((512, 4096, 256, 629146, 20, 8, 24, 0), (32, 1478, 264)),
            ((512, 16384, 128, 3000000, 20, 4, 32, 0), (28, 1334, 128)),
            ((27792, 27792, 128, 173796, 20, 4, 32, 64), (76, 256, 128)),
        ]
        for dims, expected in cases:
            with self.subTest(dims=dims):
                self.assertEqual(
                    choose_tiles(
                        *dims[:-1],
                        tlb_entries=dims[-1],
                        cache=cache,
                        planner="paper",
                        itemsize=8,
                    ),
                    expected,
                )

    def test_paper_default_and_contiguous_opt_in(self):
        args = (22835, 22835, 128, 676439, 20, 16)
        cache = Cache(2 << 20, 120 << 20, 4096)

        def plain(planner):
            return next(
                p
                for p in candidates(*args, cache=cache, **planner)
                if p.name == "M4N4_identity_KNM"
            )

        paper = plain({})
        self.assertEqual(paper.planner, "paper")
        self.assertEqual(paper.tiles, (144, 22835, 128))
        self.assertTrue(paper.sparse_model)
        contiguous = plain(dict(planner="contiguous"))
        self.assertFalse(contiguous.sparse_model)
        self.assertLess(contiguous.tiles.k_tile, 22835)
        self.assertEqual(paper.measure_args()["planner"], "paper")

    def test_paper_partition(self):
        # Seven 2-row panels. Sorted by cost they are 1,3,0,5,2,4,6.
        offsets = [0, 1, 3, 3, 3, 5, 7, 7, 8, 10, 14, 15, 17, 24]
        self.assertEqual(panel_order(offsets, 2, 6), [1, 6, 5, 3, 4, 2, 0])
        self.assertEqual(panel_order([0] * 14, 2, 6), [0, 6, 3, 1, 5, 4, 2])
        self.assertEqual(static_cuts(13, 6, 2), [0, 12, 13])
        self.assertEqual(static_cuts(13, 6, 4), [0, 6, 12, 13, 13])
        self.assertEqual(static_cuts(17, 4, 3), [0, 8, 16, 17])

    def test_paper_guards(self):
        args = (1, 3, 32, 0, 20, 8, 48)
        cache = Cache(8, 8, 1)
        self.assertEqual(choose_tiles(*args, planner="paper", cache=cache), (8, 3, 48))
        self.assertEqual(
            choose_tiles(*args, planner="paper", cache=cache, tlb_entries=1), (8, 1, 48)
        )
        for settings in (dict(planner="other"), dict(planner="paper", itemsize=2)):
            with self.assertRaises(ValueError):
                choose_tiles(*args, **settings)

    def test_tlb_uses_full_stride(self):
        def kc(n=128, **kwargs):
            return choose_tiles(
                512,
                65536,
                n,
                1000,
                20,
                4,
                64,
                cache=Cache(2 << 20, 60 << 20, 4096),
                n_tile=32,
                **kwargs,
            ).k_tile

        self.assertEqual(kc(tlb_entries=64), 512)
        self.assertEqual(kc(tlb_entries=128), 1024)
        self.assertEqual(kc(tlb_entries=64, itemsize=8), 256)
        self.assertEqual(kc(n=129, tlb_entries=64), 508)
        self.assertEqual(kc(n=2048, tlb_entries=1), 1)
        self.assertEqual(kc(tlb_entries=64, k_tile=0), 65536)
        self.assertEqual(kc(tlb_entries=100000), kc())
        self.assertGreater(kc(), 1024)

    def test_cache_sizing(self):
        dims = (100000, 100000, 2048, 10000000, 4, 8, 32)
        cache = Cache(1 << 20, 16 << 20, 4096)
        sparse = choose_tiles(*dims, cache=cache)
        dense = choose_tiles(*dims, cache=cache, sparse_a=False)
        self.assertGreater(sparse.k_tile, dense.k_tile)
        self.assertEqual(sparse.m_tile % 8, 0)
        self.assertEqual(sparse.n_tile % 32, 0)
        self.assertLess(
            choose_tiles(*dims, cache=cache._replace(l2=cache.l2 // 2)).k_tile,
            sparse.k_tile,
        )
        self.assertLess(
            choose_tiles(*dims, cache=cache._replace(l3=cache.l3 // 2)).m_tile,
            sparse.m_tile,
        )
        self.assertEqual(choose_tiles(1, 3, 7, 0, 20, 8, 32, cache=cache), (8, 3, 7))
        self.assertEqual(
            choose_tiles(*dims, cache=cache, m_tile=0, k_tile=0, n_tile=0),
            (0, 100000, 2048),
        )
        for options in (dict(tlb_entries=-1), dict(cache=Cache(0, 1)), dict(m_tile=-1)):
            with self.assertRaises(ValueError):
                choose_tiles(*dims, **options)

    def test_sparse_tile_reads_only_selected_rows(self):
        # A tall sparse matrix can keep an entire reduction in cache even
        # when an equivalent dense B tile would exceed the L2 budget.
        args = (18000, 18000, 128, 160000, 20, 4, 64)
        cache = Cache(2 << 20, 60 << 20, 4096)
        self.assertEqual(choose_tiles(*args, cache=cache).k_tile, 18000)
        self.assertEqual(choose_tiles(*args, cache=cache, tlb_entries=64).k_tile, 512)
        self.assertLess(choose_tiles(*args, cache=cache, sparse_a=False).k_tile, 18000)

    def test_tile_options(self):
        for invalid in (dict(m_tile=-1), dict(n_tile=2**32), dict(schedule="KMN")):
            with self.assertRaises(ValueError):
                measure(None, None, "M4N4_identity", 4, **invalid)
        plans = candidates(
            7,
            5,
            33,
            6,
            2,
            4,
            methods=["M3N2_custom"],
            schedule="NKM",
            load_balance=True,
            tlb_entries=32,
        )
        self.assertEqual(len(plans), 1)
        self.assertTrue(plans[0].load_balance)
        self.assertEqual(plans[0].method, "M3N2_custom")

    def test_saved_policy(self):
        path = ROOT / "data/policies/mapping_9b680.txt"
        saved = Policy.from_file(path)
        self.assertEqual(saved.mapping[3], (7,))
        self.assertEqual(saved.mapping[10], (10,))
        mapping = {raw: set(parts) for raw, parts in enumerate(saved.mapping)}
        mapping[0] = 0
        self.assertEqual(Policy(4, mapping).name, saved.name)
        self.assertEqual(Policy(4, mapping.__getitem__).name, saved.name)

    def test_invalid_policy(self):
        for invalid in (
            {1: 1, 2: 2},  # missing entry
            {1: 1, 2: 2, 3: [1]},  # dropped nonzero
            {1: 1, 2: 2, 3: [1, 3]},  # double counted nonzero
            {1: 5, 2: 2, 3: 3},  # outside panel
            {1: 1, 2: 2, 3: []},
            {1: 1, 2: 2, 3: 3, 4: 1},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                Policy(2, invalid)
        bad = self.root / "bad.txt"
        bad.write_text("2\n1: [1]\n1: [2]\n2: [2]\n3: [3]\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            Policy.from_file(bad)

    def test_exact_policy_choices(self):
        # Both policies have the same kernels. Only their decision for 111 differs.
        mapping = {1: {1}, 2: {2}, 3: {7}, 4: {4}, 5: {7}, 6: {7}, 7: {7}}
        whole = Policy(3, mapping)
        split = Policy(3, {**mapping, 7: {1, 2, 4}})
        self.assertEqual(whole.masks, split.masks)
        self.assertEqual(Policy(3, {**mapping, 7: [4, 1, 2]}).name, split.name)
        self.assertNotEqual(whole.name, split.name)
        path = self.root / "column.smtx"
        path.write_text("3,1,3\n0 1 2 3\n0 0 0\n")
        matrix = read_matrix(path)
        with build(whole, split) as lib:
            for policy, columns in ((whole, 1), (split, 3)):
                result = measure(lib, matrix, policy.name, 33, samples=1, target_ms=1)
                self.assertEqual(result["required_storage"], 4 * (4 + columns + 3))

    def test_suitesparse_preset(self):
        name = (ROOT / "data/filelists/suitesparse.txt").read_text().splitlines()[0]
        path = self.root / name
        path.parent.mkdir(parents=True)
        path.write_text(
            "%%MatrixMarket matrix coordinate pattern general\n13 6 3\n1 1\n4 2\n13 4\n"
        )
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "bench.py"),
                "--preset",
                "suitesparse",
                "-d",
                str(self.root),
                "--mtx-range",
                "0_1",
                "--samples",
                "1",
                "--batch-ms",
                "1",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        rows = list(csv.DictReader(result.stdout.splitlines()))
        self.assertEqual([r["n"] for r in rows], ["32", "128"])
        for row in rows:
            self.assertEqual(row["numThreads"], "20")
            self.assertEqual(row["dtype"], "float64")
            self.assertEqual(row["planner"], "paper")
            self.assertEqual(row["correct"], "correct")

    def test_compare_planners(self):
        # Leave a partial panel and enough whole tiles to use two workers.
        path = self.root / "small.smtx"
        path.write_text("13,8,7\n0 1 2 2 2 3 4 4 4 5 5 5 6 7\n0 1 0 2 1 3 4\n")
        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "bench.py"),
                "-m",
                str(path),
                "--planner",
                "both",
                "--report-all",
                "--dispatcher",
                "python",
                "--threads",
                "2",
                "--bcols",
                "128",
                "--samples",
                "1",
                "--batch-ms",
                "1",
                "--m-tile",
                "4",
                "--n-tile",
                "31",
                "--k-tile",
                "3",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        rows = list(csv.DictReader(result.stdout.splitlines()))
        self.assertEqual({r["planner"] for r in rows}, {"paper", "contiguous"})
        self.assertEqual({r["k_tile"] for r in rows}, {"3"})
        self.assertTrue(all(r["timing_rounds"] in {"1", "3", "5"} for r in rows))
        self.assertTrue(
            all(r["correct"] == "correct" and r["dispatcher"] == "python" for r in rows)
        )
        self.assertEqual({r["load_balance"] for r in rows}, {"True", "False"})
        self.assertTrue(all("M4N4" in r["name"] for r in rows))

    def test_native_sweep(self):
        # Mimic one DLMC input at the exact relative path in the paper list.
        name = (ROOT / "data/filelists/dlmc_60_to_95.txt").read_text().splitlines()[0]
        path = self.root / name
        path.parent.mkdir(parents=True)
        path.write_text("9, 5, 6\n0 2 2 3 3 4 4 5 5 6\n4 0 3 1 4 0\n")
        output = self.root / "results.csv"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "bench.py"),
                "--preset",
                "dlmc",
                "-d",
                str(self.root),
                "--mtx_range",
                "0_1",
                "--all",
                "--load-balance",
                "--no-sparse-a",
                "--threads",
                "1_2",
                "--bcols",
                "33",
                "--samples",
                "1",
                "--batch-ms",
                "1",
                "--m-tile",
                "4",
                "--k-tile",
                "3",
                "--n-tile",
                "13",
                "--schedule",
                "both",
                "-o",
                str(output),
            ],
            check=True,
        )
        with output.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 2 * len(METHODS) * len(SCHEDULES))
        self.assertEqual(
            {r["name"] for r in rows},
            {f"Mojo_{m}_{order}_LB" for m in METHODS for order in SCHEDULES},
        )
        for row in rows:
            self.assertEqual(row["correct"], "correct")
            self.assertEqual(row["planner"], "paper")
            self.assertEqual(row["workers"], row["numThreads"])
            if row["workers"] == "1":
                self.assertEqual(row["dispatcher"], "serial")
            else:
                self.assertIn(row["dispatcher"], ("python", "openmp"))
            self.assertEqual(row["nnz"], "6")
            self.assertEqual(row["dtype"], "float32")
            self.assertIn(row["schedule"], row["name"])
            self.assertEqual(row["load_balance"], "True")
            self.assertEqual(row["sparse_a"], "False")
            self.assertEqual(row["tlb_entries"], "0")
            self.assertGreater(int(row["page_size"]), 0)
            # Round the requested four rows up to a whole number of panels.
            mr = int(row["name"].split("_")[1].split("N")[0][1:])
            self.assertEqual(int(row["m_tile"]), ((4 + mr - 1) // mr) * mr)
            self.assertEqual(row["k_tile"], "3")
            self.assertEqual(row["n_tile"], "13")
            self.assertGreater(float(row["time median"]), 0)


if __name__ == "__main__":
    unittest.main()
