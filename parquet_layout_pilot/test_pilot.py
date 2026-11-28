import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import random
import runpy
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np

from parquet_layout_pilot import analyze, run, verify_geometry
from tools.sfc_cost_2d import analytical_cost_pair, analytical_crossings, morton_key, summarize


class CostAndAnalysisTests(unittest.TestCase):
    def test_independent_full_grid_geometry_oracle(self):
        self.assertEqual(verify_geometry.verify_small_reference(), {
            "layout_query_pairs": 4218, "individual_segment_checks": 256,
        })
        for p in (-1, 11, True):
            with self.assertRaises(ValueError):
                verify_geometry.decode_order(p, "ZC")
        with self.assertRaises(ValueError):
            verify_geometry.decode_order(2, "RANDOM")
        for points in ([], [[0.5, 0]], [[-1, 0]], [[1024, 0]]):
            with self.assertRaises(ValueError):
                verify_geometry.SegmentOracle(points)
        oracle = verify_geometry.SegmentOracle([[0, 0], [3, 3]])
        for query in (((2, 0), (1, 1)), ((0.5, 0), (1, 1)), ((0, 0), (1025, 1))):
            with self.assertRaises(ValueError):
                oracle.crossings_per_segment(query)
        self.assertEqual(int(oracle.crossings_per_segment(((2, 1), (2, 3))).sum()), 0)
        outside = verify_geometry.SegmentOracle([[0, 0], [3, 3]])
        self.assertEqual(int(outside.crossings_per_segment(((1, 1), (3, 3))).sum()), 0)
        self.assertEqual(int(outside.boundary_intersections_per_segment(((1, 1), (3, 3))).sum()), 2)

    def test_full_grid_audit_preserves_inputs_and_reports_mismatches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "geometric").mkdir()
            run.write_json(root / "run.json", {"config": {"bits": 1}})
            query = {"query_id": "Q", "workload": "W1", "x1": 0, "y1": 0, "x2": 1, "y2": 1}
            run.write_csv(root / "queries.csv", [query])
            features = [
                {**query, "layout": layout, "bits": 1, "grid_boundary_intersections": 1,
                 "grid_crossings": 1}
                for layout in verify_geometry.LAYOUTS
            ]
            feature_path = root / "geometric/grid_features.csv"
            run.write_csv(feature_path, features)
            original = {path: path.read_bytes() for path in
                        (root / "run.json", root / "queries.csv", feature_path)}
            with contextlib.redirect_stdout(io.StringIO()):
                report = verify_geometry.audit(root)
            self.assertEqual(report["status"], "passed")
            self.assertEqual(report["compared_pairs"], 3)
            self.assertEqual(report["segments_per_curve"], 3)
            self.assertEqual(report["mismatches"], [])
            self.assertEqual(report["recorded_crossing_pairs"], 3)
            self.assertEqual(report["crossing_semantics"], "endpoint-membership-v1")
            for path, content in original.items():
                self.assertEqual(path.read_bytes(), content)
            output = root / "geometric/verification"
            self.assertEqual(report["counts_sha256"],
                             hashlib.sha256((output / "full_curve_counts.csv").read_bytes()).hexdigest())
            features[0]["grid_crossings"] = 2
            run.write_csv(feature_path, features)
            with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(AssertionError, "1 mismatched"):
                verify_geometry.audit(root)
            failed = json.loads((output / "full_curve_audit.json").read_text())
            self.assertEqual(failed["status"], "failed")
            self.assertEqual(len(failed["mismatches"]), 1)
            self.assertEqual(failed["mismatches"][0]["layout"], "HC")
            self.assertEqual(failed["mismatches"][0]["recorded_error"], 1)
            self.assertEqual(failed["mismatches"][0]["analytical_error"], 0)

    def test_historical_geometry_columns_are_not_reinterpreted_as_crossings(self):
        row = {"grid_crossings": 4, "grid_boundary_crossings": 10,
               "grid_boundary_feature_seconds": 0.1}
        with self.assertWarnsRegex(FutureWarning, "historical geometric diagnostic"):
            normalized = analyze.normalize_boundary_intersection_fields(row.copy())
        self.assertEqual(normalized, {
            "grid_crossings": 4, "grid_boundary_intersections": 10,
            "grid_boundary_intersection_seconds": 0.1,
        })
        self.assertEqual(row["grid_boundary_crossings"], 10)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            analyze.normalize_boundary_intersection_fields({
                "grid_boundary_crossings": 10, "grid_boundary_intersections": 4,
            })

    def test_common_crossing_contract(self):
        helpers = runpy.run_path(str(run.ROOT / "tests/test_hilbert_cost_2d_reference.py"))
        for p in range(4):
            side = 1 << p
            points = [(x, y) for x in range(side) for y in range(side)]
            orders = {
                "HC": helpers["curve_points"](p),
                "ZC": sorted(points, key=lambda point: morton_key(p, point)),
                "LEX": points,
            }
            for x1 in range(side):
                for x2 in range(x1 + 1, side + 1):
                    for y1 in range(side):
                        for y2 in range(y1 + 1, side + 1):
                            query = ((x1, y1), (x2, y2))
                            for layout, order in orders.items():
                                reference = summarize(order, query)
                                self.assertEqual(analytical_crossings(p, layout, query), reference.crossings)
                                self.assertEqual(analytical_cost_pair(p, layout, query),
                                                 (reference.local, reference.global_span))
            shuffled = list(points)
            random.Random(7).shuffle(shuffled)
            query = ((0, 0), (1, side))
            mask = [x == 0 for x, y in shuffled]
            self.assertEqual(summarize(shuffled, query).crossings,
                             sum(a != b for a, b in zip(mask, mask[1:])))

    def test_query_workloads_are_reproducible_and_distinct(self):
        config = run.Config(queries_per_workload=10)
        first = run.generate_queries(config)
        self.assertEqual(first, run.generate_queries(config))
        self.assertEqual(len(first), 50)
        self.assertEqual(len({query["query_id"] for query in first}), 50)
        for i in range(5):
            selected = [query for query in first if query["workload"] == f"W{i + 1}"]
            self.assertEqual(len(selected), 10)
            self.assertEqual(len({run.bounds(query) for query in selected}), 10)
            self.assertEqual(len({query["width"] for query in selected}), 1)
        with self.assertRaises(ValueError):
            run.generate_queries(run.Config(bits=1, queries_per_workload=1))

    def test_dataset_and_layout_reproducibility(self):
        config = run.Config(rows=256)
        sources = []
        for dataset in run.DATASETS:
            arrays, info = run.generate_dataset(dataset, config)
            again, info_again = run.generate_dataset(dataset, config)
            self.assertEqual(info, info_again)
            for name in run.COLUMNS:
                np.testing.assert_array_equal(arrays[name], again[name])
            for layout in run.LAYOUTS:
                indices = run.layout_indices(arrays, layout, config.bits)
                np.testing.assert_array_equal(np.sort(indices), np.arange(config.rows))
                np.testing.assert_array_equal(indices, run.layout_indices(arrays, layout, config.bits))
            sources.append(arrays)
        np.testing.assert_array_equal(sources[0]["id"], sources[1]["id"])
        np.testing.assert_array_equal(sources[0]["value"], sources[1]["value"])

    def test_correlations_and_undefined_cases(self):
        np.testing.assert_array_equal(analyze.average_ranks([3, 1, 1, 4]), [3, 1.5, 1.5, 4])
        positive = analyze.correlation([1, 2, 3], [4, 5, 6])
        self.assertAlmostEqual(positive["pearson"], 1)
        self.assertAlmostEqual(positive["spearman"], 1)
        self.assertAlmostEqual(analyze.correlation([1, 2, 3], [3, 2, 1])["spearman"], -1)
        zero = analyze.correlation([1, 2, 3], [1, 0, 1])
        self.assertEqual(zero["status"], "ok")
        self.assertAlmostEqual(zero["pearson"], 0)
        for x, y, status in (
            ([1, 1, 1], [1, 2, 3], "constant_predictor"),
            ([1, 2, 3], [1, 1, 1], "constant_target"),
            ([1, 1, 1], [2, 2, 2], "constant_both"),
            ([None] * 3, [1, 2, 3], "not_applicable"),
            ([1, 2], [2, 3], "insufficient_pairs"),
        ):
            result = analyze.correlation(x, y)
            self.assertEqual(result["status"], status)
            self.assertIsNone(result["pearson"])
            self.assertIsNone(result["spearman"])
        with self.assertRaises(ValueError):
            analyze.correlation([1, None, 3], [1, 2, 3])
        with self.assertRaises(ValueError):
            analyze.correlation([1, float("nan"), 3], [1, 2, 3])

    def test_tied_predictions_do_not_get_a_free_correct_choice(self):
        rows = [
            {"dataset": "uniform", "workload": "W1", "query_id": "Q",
             "layout": layout, "grid_crossings": crossing, "trace_returned_bytes": actual}
            for layout, crossing, actual in (("HC", 1, 100), ("ZC", 1, 200), ("LEX", 2, 90))
        ]
        result = analyze.selection_diagnostics(rows)[0]
        self.assertEqual(result["predicted_count"], 2)
        self.assertEqual(result["any_predicted_minimizer_is_best"], 0)
        self.assertAlmostEqual(result["optimistic_regret"], 100 / 90 - 1)
        self.assertAlmostEqual(result["pessimistic_regret"], 200 / 90 - 1)
        fixed = analyze.fixed_layout_baselines(rows)
        hc = next(row for row in fixed if row["layout"] == "HC")
        self.assertAlmostEqual(hc["mean_regret"], 100 / 90 - 1)

    def test_workload_choices_use_one_layout_and_preserve_ties(self):
        rows = []
        for query_id, measurements in (
            ("Q1", (("HC", 1, 100), ("ZC", 3, 50), ("LEX", 10, 500))),
            ("Q2", (("HC", 3, 100), ("ZC", 1, 300), ("LEX", 10, 500))),
        ):
            for layout, crossing, byte_count in measurements:
                rows.append({
                    "dataset": "uniform", "workload": "W1", "query_id": query_id,
                    "layout": layout, "grid_boundary_intersections": crossing,
                    "grid_crossings": 0 if layout == "ZC" else 1,
                    "trace_returned_bytes": byte_count,
                })
        choices = analyze.workload_selection_diagnostics(rows, "grid_boundary_intersections")
        self.assertEqual({row["workload"] for row in choices}, {"W1", "ALL"})
        for row in choices:
            self.assertEqual(row["queries"], 2)
            self.assertEqual(row["predicted_layouts"], "HC|ZC")
            self.assertEqual(row["optimistic_mean_bytes"], 100)
            self.assertEqual(row["pessimistic_mean_bytes"], 175)
            self.assertEqual(row["pessimistic_regret"], 0.75)
        transition_choices = analyze.workload_selection_diagnostics(rows, "grid_crossings")
        self.assertTrue(all(row["predicted_layouts"] == "ZC" for row in transition_choices))
        with self.assertRaises(ValueError):
            analyze.workload_selection_diagnostics(rows[:-1], "grid_boundary_intersections")

    def test_shared_plot_limits_include_both_datasets(self):
        import matplotlib.figure
        summaries, cells = [], []
        for dataset in run.DATASETS:
            for index, area in enumerate(run.AREAS):
                for layout in run.LAYOUTS:
                    scale = 1 if dataset == "uniform" else 20
                    summaries.append({
                        "dataset": dataset, "layout": layout, "actual_area_fraction": area,
                        "read_bytes_median": 10 * scale, "read_bytes_q25": 5 * scale,
                        "read_bytes_q75": 20 * scale, "native_seconds_median": 0.01 * scale,
                        "native_seconds_q25": 0.005 * scale, "native_seconds_q75": 0.02 * scale,
                    })
                    for feature in ("grid_crossings", "record_crossings"):
                        cells.append({
                            "dataset": dataset, "layout": layout, "workload": f"W{index + 1}",
                            "feature": feature, "target": "trace_returned_bytes",
                            "status": "ok", "spearman": 0.5,
                        })
        checked = []
        def inspect(fig, path, **kwargs):
            if Path(path).stem == "native_time_by_range":
                self.assertGreaterEqual(fig.axes[0].get_ylim()[1], 400)
                checked.append(True)
        with patch.object(matplotlib.figure.Figure, "savefig", inspect):
            analyze.make_figures(Path("."), {
                "datasets": run.DATASETS, "layouts": run.LAYOUTS, "area_fractions": run.AREAS,
            }, summaries, cells)
        self.assertEqual(len(checked), 2)

    def test_centering_compares_the_same_structured_candidates(self):
        rows = [
            {"dataset": "uniform", "query_id": "Q", "layout": layout,
             "grid_crossings": None if layout == "RANDOM" else value,
             "grid_key_span": None if layout == "RANDOM" else value,
             "record_crossings": value, "trace_returned_bytes": byte_count,
             "native_seconds_median": byte_count / 1000}
            for layout, value, byte_count in (
                ("HC", 2, 10), ("ZC", 4, 20), ("LEX", 6, 30), ("RANDOM", 100, 40)
            )
        ]
        selected = [row for row in analyze.query_centered_correlations(rows)
                    if row["feature"] == "record_crossings" and row["target"] == "trace_returned_bytes"]
        self.assertEqual([row["layouts_per_query"] for row in selected], [3, 4])
        self.assertEqual([row["n"] for row in selected], [3, 4])
        self.assertAlmostEqual(selected[0]["pearson"], 1)
        self.assertLess(selected[1]["pearson"], 1)


class PilotIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="parquet-pilot-test-")
        cls.addClassCleanup(cls.temp.cleanup)
        cls.output = Path(cls.temp.name) / "smoke"
        with contextlib.redirect_stdout(io.StringIO()):
            run.run(cls.output, run.Config(
                rows=256, queries_per_workload=3, repetitions=1, row_group_rows=64
            ))

    def test_exact_cartesian_matrix_and_repetitions(self):
        manifest = json.loads((self.output / "run.json").read_text())
        self.assertEqual(manifest["status"], "complete")
        self.assertEqual(manifest["configuration_cells"], 40)
        self.assertEqual(manifest["observations"], 120)
        self.assertEqual(manifest["crossing_semantics"], "endpoint-membership-v1")
        with (self.output / "native_timings.csv").open() as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 120)
        rows = analyze.read_observations(self.output / "observations.csv")
        identities = {(row["dataset"], row["layout"], row["query_id"]) for row in rows}
        self.assertEqual(len(identities), 120)
        for row in rows:
            self.assertGreater(row["trace_returned_bytes"], 0)
            self.assertGreater(row["native_seconds_median"], 0)
            self.assertLessEqual(row["matching_row_groups_oracle"], row["candidate_row_groups"])
            if row["layout"] == "RANDOM":
                self.assertIsNone(row["grid_crossings"])
                self.assertIsNone(row["grid_boundary_intersections"])
            else:
                self.assertLessEqual(row["record_crossings"], row["grid_crossings"])
                self.assertGreaterEqual(row["grid_boundary_intersections"], row["grid_crossings"])
                if row["layout"] == "HC":
                    self.assertEqual(row["grid_boundary_intersections"], row["grid_crossings"])

    def test_geometric_reanalysis_preserves_raw_measurements(self):
        names = ("queries.csv", "observations.csv", "features.csv", "native_timings.csv",
                 "traces.jsonl.gz", "profiles.jsonl.gz", "environment.json", "files.json", "run.json")
        before = {name: hashlib.sha256((self.output / name).read_bytes()).hexdigest() for name in names}
        result = analyze.analyze_geometric_run(self.output)
        after = {name: hashlib.sha256((self.output / name).read_bytes()).hexdigest() for name in names}
        self.assertEqual(before, after)
        self.assertEqual(result["observations"], 120)
        self.assertEqual(result["configuration_cells"], 40)
        self.assertEqual(result["grid_query_layout_pairs"], 45)
        self.assertFalse(result["measurements_reexecuted"])
        self.assertEqual(result["input_sha256"]["observations.csv"], before["observations.csv"])
        with (self.output / "geometric/workload_choices.csv").open() as stream:
            choices = list(csv.DictReader(stream))
        self.assertEqual(len(choices), 24)
        self.assertEqual({row["feature"] for row in choices}, {"grid_boundary_intersections", "grid_crossings"})
        report = (self.output / "geometric/REPORT.md").read_text()
        self.assertIn("contributes 0", report)
        self.assertIn("not a crossing count", (self.output / "REPORT.md").read_text())

    def test_historical_observations_are_read_without_rewriting_raw_values(self):
        names = ("run.json", "queries.csv", "observations.csv")
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            for name in names:
                content = (self.output / name).read_bytes()
                if name == "observations.csv":
                    content = content.replace(b"grid_boundary_intersections", b"grid_boundary_crossings")
                    content = content.replace(b"grid_boundary_intersection_seconds", b"grid_boundary_feature_seconds")
                (output / name).write_bytes(content)
            original = (output / "observations.csv").read_bytes()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always", FutureWarning)
                result = analyze.analyze_geometric_run(output)
            self.assertTrue(caught)
            self.assertEqual(result["schema"], "crossings-and-boundary-intersections-v2")
            self.assertEqual((output / "observations.csv").read_bytes(), original)

    def test_geometric_reanalysis_rejects_wrong_legacy_semantics(self):
        rows = analyze.read_observations(self.output / "observations.csv")
        next(row for row in rows if row["layout"] == "ZC")["grid_crossings"] += 1
        with patch.object(analyze, "read_observations", return_value=rows):
            with self.assertRaisesRegex(ValueError, "endpoint-transition contract"):
                analyze.analyze_geometric_run(self.output)

    def test_pruning_and_profiler_measurement_boundary(self):
        cases = json.loads((self.output / "preflight/report.json").read_text())["cases"]
        self.assertLess(cases["empty"]["trace_returned_bytes"], cases["one_group"]["trace_returned_bytes"])
        self.assertLess(cases["one_group"]["trace_returned_bytes"], cases["all_groups"]["trace_returned_bytes"])
        self.assertEqual(cases["one_group"]["result_rows"], 4096)
        self.assertGreater(cases["one_group"]["profile_reported_rows_scanned"], 4096)
        for case in cases.values():
            self.assertEqual(case["trace_returned_bytes"], sum(e["returned"] for e in case["events"]))
            self.assertEqual(case["trace_returned_bytes"],
                             case["trace_body_returned_bytes"] + case["trace_metadata_returned_bytes"])

    def test_output_files_and_no_overwrite(self):
        for name in ("REPORT.md", "summary.csv", "correlations.csv", "pooled_correlations.csv",
                     "query_centered_correlations.csv", "selection_diagnostics.csv",
                     "read_cost_by_range.png", "native_time_by_range.png", "correlation_heatmaps.png",
                     "geometric/REPORT.md", "geometric/grid_features.csv", "geometric/workload_choices.csv"):
            self.assertTrue((self.output / name).is_file(), name)
        with self.assertRaises(FileExistsError):
            run.run(self.output, run.Config())


if __name__ == "__main__":
    unittest.main()
