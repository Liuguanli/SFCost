import ast
import itertools
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import warnings

from sfc_crossings import Curve, inclusive_cell_bounds
from sfc_crossings import _reference as reference
from sfc_crossings.provenance import repository_backend, repository_source_names
from tools import cost_function as legacy
from tools import sfc_cost_2d as costs
from tools.hilbert_cost_2d_reference import HilbertAnalyticalPattern2D
from tools.ordering import LCOrdering, ZCOrdering


ROOT = Path(__file__).resolve().parents[1]


class NativeIntegrationTests(unittest.TestCase):
    def test_shared_metrics_and_local_cost_keep_their_meaning(self):
        query = ((2, 2), (4, 5))
        with patch.object(costs, "analytical_local_cost_reference", side_effect=AssertionError("fallback")), \
                patch.object(costs, "analytical_boundary_crossings_reference", side_effect=AssertionError("fallback")):
            for name, intersections in (("HC", 4), ("ZC", 6), ("LEX", 10)):
                self.assertEqual(costs.analytical_boundary_crossings(3, name, query), 4)
                self.assertEqual(costs.analytical_boundary_intersections(3, name, query), intersections)
                self.assertEqual(costs.analytical_crossings(3, name, query), 4)
                self.assertEqual(costs.analytical_local_cost(3, name, query), 2)
                self.assertEqual(costs.analytical_local_cost(3, name, ((0, 0), (8, 8))), 1)

    def test_python_references_remain_independent(self):
        with patch.object(Curve, "count", side_effect=AssertionError("native oracle")), \
                patch.object(Curve, "boundary_intersections", side_effect=AssertionError("native oracle")), \
                patch.object(Curve, "endpoint_transitions", side_effect=AssertionError("native oracle")):
            for name, expected in (("HC", 4), ("ZC", 6), ("LEX", 10)):
                query = ((2, 2), (4, 5))
                self.assertEqual(costs.analytical_boundary_intersections_reference(3, name, query), expected)
                self.assertEqual(costs.analytical_boundary_crossings_reference(3, name, query), 4)
                self.assertEqual(costs.analytical_crossings_reference(3, name, query), 4)
                self.assertEqual(costs.analytical_local_cost_reference(3, name, query), 2)
            self.assertEqual(legacy.calculate_in_out_lc_reference(((2, 2), (3, 4)), 3), 2)
            self.assertEqual(legacy.calculate_in_out_zc_reference(((1, 2), (1, 2)), 3), 2)
            n = 1 << 128
            self.assertEqual(costs.analytical_boundary_crossings_reference(
                128, "LEX", ((0, 0), (n, n))), 0)

    def test_legacy_adapters_flag_endpoint_crossing_semantics(self):
        for function, query, expected in (
            (legacy.calculate_in_out_zc, ((1, 2), (1, 2)), 2),
            (legacy.calculate_in_out_lc, ((2, 2), (3, 4)), 4),
        ):
            with self.assertWarnsRegex(FutureWarning, "exact endpoint-membership crossings"):
                self.assertEqual(function(query, bit_num=3), expected)
        with self.assertWarns(FutureWarning):
            self.assertEqual(legacy.calculate_in_out_hilbert([((2, 2), (4, 5))], p=3), 4)
        query = ((1, 1, 1), (2, 2, 2))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.assertEqual(
                legacy.calculate_in_out_zc(query, bit_num=2, d=3),
                Curve.z_order((2,) * 3).count(*inclusive_cell_bounds(*query)),
            )
            self.assertEqual(
                legacy.calculate_in_out_hilbert([((1,) * 3, (3,) * 3)], p=2, n=3),
                Curve.hilbert(2, 3).count((1,) * 3, (3,) * 3),
            )
            self.assertEqual(
                legacy.count_move_in_out((4, 4, 16, 16), query_range_length=64, page_size=1),
                Curve.hilbert(4, 2).count((1, 1), (4, 4)),
            )

    def test_native_horizontal_side_adapter(self):
        for p in (3, 64):
            n = 1 << p
            boundaries, ranges = [], []
            for boundary in (0, 1, 2, n // 2, n - 1, n):
                for interval in ((0, n), (0, 1), (1, n - 1), (1, 1)):
                    boundaries.append(boundary)
                    ranges.append(interval)
            expected = sum(HilbertAnalyticalPattern2D(p).count_horizontal(b, interval)
                           for b, interval in zip(boundaries, ranges))
            with self.assertWarns(FutureWarning):
                self.assertEqual(legacy.calculate_in_out_hilbert_edge(boundaries, ranges, p), expected)
        with self.assertRaises(ValueError):
            legacy.calculate_in_out_hilbert_edge([1, 2], [(0, 1)])

    def test_inclusive_conversion_is_explicit_and_validated(self):
        self.assertEqual(inclusive_cell_bounds((2, 2), (3, 4)), ((2, 2), (4, 5)))
        for lower, upper in (((0, 0), (True, 1)), ((0, 0), (1.0, 1)),
                             ((2, 1), (1, 2)), ((0,), (1,)), ((-1, 0), (1, 1))):
            with self.assertRaises(ValueError):
                inclusive_cell_bounds(lower, upper)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            for query in (((0, 0), (8, 1)), ((0, 0, 0), (1, 1, 1))):
                with self.assertRaises(ValueError):
                    legacy.calculate_in_out_lc(query, bit_num=3)

    def test_experiment_dispatch_uses_native_counts(self):
        with patch.object(Curve, "count", autospec=True, return_value=7) as count, \
                warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.assertEqual(legacy.my_worst_case_bound_zc([(100, 100, 140, 140)], 8, page_size=1), 7)
            self.assertEqual(legacy.my_worst_case_bound_lc([(100, 100, 140, 140)], 8, page_size=1), 7)
            self.assertEqual(count.call_count, 2)
            zc = count.call_args_list[0].args[0]
            self.assertEqual(zc.sequence, (0, 1) * zc.bits[0])
        with patch.object(Curve, "count_many", autospec=True, return_value=[9]) as batch, \
                warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            self.assertEqual(legacy.my_worst_case_bound_hc([(100, 100, 140, 140)], 8, page_size=1), 9)
            batch.assert_called_once()

    def test_legacy_dataset_axis_order_matches_native_adapters(self):
        for d, p in ((2, 3), (3, 2)):
            cells = tuple(itertools.product(range(1 << p), repeat=d))
            for encoder_type, factory in ((ZCOrdering, Curve.z_order), (LCOrdering, Curve.linear)):
                encoder = encoder_type(p, d, False)
                ordered = sorted(cells, key=lambda point: encoder.transform(
                    tuple(format(value, f"0{p}b") for value in point)))
                curve = factory((p,) * d, axis_order=tuple(range(d)))
                self.assertEqual(list(reference.path(curve)), ordered)
                lower, upper = (1,) * d, (3,) * (d - 1) + (2,)
                self.assertEqual(curve.count(lower, upper),
                                 reference.endpoint_count(curve, lower, upper, points=ordered))

    def test_notebook_native_entry_points(self):
        for name in ("demo.ipynb", "Figures.ipynb", "hilbert.ipynb"):
            notebook = json.loads((ROOT / "notebooks" / name).read_text())
            wanted = {"calculate_in_out", "calculate_in_out_hilbert", "plot_bmc"}
            namespace = {}
            found = []
            for cell in notebook["cells"]:
                source = "".join(cell.get("source", []))
                if not any("def " + symbol + "(" in source for symbol in wanted):
                    continue
                nodes = [node for node in ast.parse(source).body
                         if isinstance(node, ast.FunctionDef) and node.name in wanted]
                found.extend(node.name for node in nodes)
                exec(compile(ast.Module(body=nodes, type_ignores=[]), name, "exec"), namespace)
            if name == "hilbert.ipynb":
                self.assertEqual(namespace["calculate_in_out_hilbert"](((2, 2), (4, 5)), p=3), 4)
            else:
                self.assertEqual(namespace["calculate_in_out"](((1, 2), (1, 2)), bit_num=3), 2)
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                namespace["plt"] = plt
                with patch.object(plt, "show"):
                    figures = namespace["plot_bmc"]("YXYXYX", [((2, 2), (3, 4))])
                    self.assertEqual(len(figures), 1)
                    self.assertIn("C=4, independent events=4", figures[0].axes[0].get_title())
                    plt.close(figures[0])
            self.assertTrue(found)

    def test_source_snapshots_include_native_code_and_reject_stale_builds(self):
        info = repository_backend(ROOT)
        self.assertEqual(info["core"], "C11")
        self.assertEqual(info["crossing_semantics"], "endpoint-membership-v1")
        names = repository_source_names(ROOT)
        self.assertIn("sfc_crossings_lib/csrc/bmc.c", names)
        self.assertIn("sfc_crossings_lib/src/sfc_crossings/_api.py", names)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in names:
                target = root / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / name, target)
            self.assertEqual(repository_backend(root), info)
            source = root / "sfc_crossings_lib/csrc/bmc.c"
            source.write_text(source.read_text() + "\n")
            with self.assertRaisesRegex(RuntimeError, "Rebuild"):
                repository_backend(root)


if __name__ == "__main__":
    unittest.main()
