"""Independent, enumerating audit of finite-side geometric crossings.

This is a verification oracle, not the analytical estimator. It intersects
every successor segment with the rectangle using exact integer arithmetic.
Full-grid enumeration is deliberately limited to at most 10 coordinate bits.
"""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import platform
import runpy
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.sfc_cost_2d import analytical_boundary_crossings
from sfc_crossings.provenance import repository_backend, repository_source_names


LAYOUTS = ("HC", "ZC", "LEX")
MAX_BITS = 10


def decode_order(p, layout):
    """Decode all keys independently of the production encoders/patterns."""
    if type(p) is not int or not 0 <= p <= MAX_BITS:
        raise ValueError("full-grid verification supports only 0--10 coordinate bits")
    if layout not in LAYOUTS:
        raise ValueError("unknown layout: " + layout)
    n = 1 << p
    keys = np.arange(n * n, dtype=np.int64)
    if layout == "LEX":
        return np.column_stack((keys // n, keys % n))
    x, y = np.zeros_like(keys), np.zeros_like(keys)
    if layout == "ZC":
        for bit in range(p):
            x |= ((keys >> (2 * bit)) & 1) << bit
            y |= ((keys >> (2 * bit + 1)) & 1) << bit
    else:
        for bit in range(p):
            scale = 1 << bit
            rx = (keys >> 1) & 1
            ry = (keys ^ rx) & 1
            reflect = (ry == 0) & (rx == 1)
            x[reflect] = scale - 1 - x[reflect]
            y[reflect] = scale - 1 - y[reflect]
            swap = ry == 0
            saved = x[swap].copy()
            x[swap], y[swap] = y[swap], saved
            x += scale * rx
            y += scale * ry
            keys >>= 2
    return np.column_stack((x, y))


class SegmentOracle:
    def __init__(self, points):
        points = np.asarray(points)
        if (points.ndim != 2 or points.shape[1] != 2 or not len(points)
                or not np.issubdtype(points.dtype, np.integer)):
            raise ValueError("expected a nonempty sequence of integer 2D cells")
        if np.any(points < 0) or np.any(points >= 1 << MAX_BITS):
            raise ValueError("oracle coordinates must fit the 10-bit verification grid")
        centers = 2 * points.astype(np.int64) + 1
        self.start = centers[:-1]
        self.delta = centers[1:] - centers[:-1]
        self.minimum = np.minimum(centers[:-1], centers[1:])
        self.maximum = np.maximum(centers[:-1], centers[1:])

    def crossings_per_segment(self, query):
        lower, upper = query
        if (len(lower) != 2 or len(upper) != 2
                or any(type(value) is not int for value in (*lower, *upper))
                or any(not 0 <= lo <= hi <= 1 << MAX_BITS
                       for lo, hi in zip(lower, upper))):
            raise ValueError("expected ordered integer rectangle bounds within [0, 1024]")
        counts = np.zeros(len(self.start), dtype=np.uint8)
        if any(lo == hi for lo, hi in zip(lower, upper)):
            return counts
        for axis in (0, 1):
            other = 1 - axis
            for side, boundary in enumerate((lower[axis], upper[axis])):
                coordinate = 2 * boundary
                indices = np.flatnonzero(
                    (self.minimum[:, axis] < coordinate)
                    & (coordinate < self.maximum[:, axis])
                )
                delta = self.delta[indices, axis]
                denominator = np.abs(delta)
                numerator = (
                    self.start[indices, other] * denominator
                    + (coordinate - self.start[indices, axis])
                    * self.delta[indices, other] * np.sign(delta)
                )
                low = 2 * lower[other] * denominator
                high = 2 * upper[other] * denominator
                hit = (low < numerator) & (numerator < high)
                if axis == 0:
                    # Assign corners only to vertical sides. The slope sign
                    # distinguishes true entry/exit from corner-only tangency.
                    slope = self.delta[indices, 0] * self.delta[indices, 1]
                    low_entry = slope > 0 if side == 0 else slope < 0
                    high_entry = slope < 0 if side == 0 else slope > 0
                    hit |= ((numerator == low) & low_entry
                            | (numerator == high) & high_entry)
                counts[indices[hit]] += 1
        if np.any(counts > 2):
            raise AssertionError("a segment cannot cross a convex rectangle more than twice")
        return counts


def verify_small_reference():
    """Check decoding and every small-rectangle count against rational clipping."""
    helpers = runpy.run_path(str(ROOT / "tests/test_sfc_cost_2d.py"))
    pairs = 0
    for p in range(4):
        n = 1 << p
        for layout, order in helpers["curve_orders"](p).items():
            points = decode_order(p, layout)
            np.testing.assert_array_equal(points, order)
            oracle = SegmentOracle(points)
            for x1 in range(n):
                for x2 in range(x1 + 1, n + 1):
                    for y1 in range(n):
                        for y2 in range(y1 + 1, n + 1):
                            query = ((x1, y1), (x2, y2))
                            reference = helpers["geometric_crossings"](order, query)
                            actual = int(oracle.crossings_per_segment(query).sum())
                            if actual != reference:
                                raise AssertionError((p, layout, query, reference, actual))
                            pairs += 1
    query = ((1, 1), (3, 3))
    points = [(x, y) for x in range(4) for y in range(4)]
    for a in points:
        for b in points:
            actual = int(SegmentOracle([a, b]).crossings_per_segment(query)[0])
            reference = helpers["segment_crossings"](a, b, query)
            if actual != reference:
                raise AssertionError((a, b, query, reference, actual))
    return {"layout_query_pairs": pairs, "individual_segment_checks": len(points) ** 2}


def audit(run_directory):
    run_directory = Path(run_directory)
    native_backend = repository_backend(ROOT)
    input_names = ("run.json", "queries.csv", "geometric/grid_features.csv")
    inputs = {name: (run_directory / name).read_bytes() for name in input_names}
    config = json.loads(inputs["run.json"])["config"]
    p = config["bits"]
    if type(p) is not int or not 0 <= p <= MAX_BITS:
        raise ValueError("full-grid verification supports only 0--10 coordinate bits")
    queries = list(csv.DictReader(io.StringIO(inputs["queries.csv"].decode("utf-8"))))
    features = list(csv.DictReader(io.StringIO(
        inputs["geometric/grid_features.csv"].decode("utf-8"),
    )))
    query_ids = {row["query_id"] for row in queries}
    by_pair = {(row["query_id"], row["layout"]): row for row in features}
    if (not queries or len(query_ids) != len(queries) or len(by_pair) != len(features)
            or set(by_pair) != {(query_id, layout) for query_id in query_ids for layout in LAYOUTS}):
        raise ValueError("expected one feature row per unique query and structured layout")
    source_names = (
        "parquet_layout_pilot/verify_geometry.py", "tools/sfc_cost_2d.py",
        "tools/hilbert_cost_2d_reference.py", "tests/test_sfc_cost_2d.py",
        "tests/test_hilbert_cost_2d_reference.py",
        *repository_source_names(ROOT),
    )
    sources = {name: (ROOT / name).read_bytes() for name in source_names}
    preflight = verify_small_reference()
    rows, totals = [], {}
    for layout in LAYOUTS:
        started = time.perf_counter()
        points = decode_order(p, layout)
        oracle = SegmentOracle(points)
        for record in queries:
            feature = by_pair[(record["query_id"], layout)]
            bounds = tuple(int(record[name]) for name in ("x1", "y1", "x2", "y2"))
            if (bounds != tuple(int(feature[name]) for name in ("x1", "y1", "x2", "y2"))
                    or int(feature["bits"]) != p or feature["workload"] != record["workload"]):
                raise ValueError("feature/query mismatch: " + record["query_id"])
            x1, y1, x2, y2 = bounds
            query = ((x1, y1), (x2, y2))
            analytical = analytical_boundary_crossings(p, layout, query)
            counts = oracle.crossings_per_segment(query)
            reference = int(counts.sum())
            recorded = int(feature["grid_boundary_crossings"])
            rows.append({
                "query_id": record["query_id"], "workload": record["workload"],
                "layout": layout, "bits": p, "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "reference_boundary_crossings": reference, "recorded_boundary_crossings": recorded,
                "analytical_boundary_crossings": analytical, "recorded_error": recorded - reference,
                "analytical_error": analytical - reference,
                "one_crossing_segments": int(np.count_nonzero(counts == 1)),
                "two_crossing_segments": int(np.count_nonzero(counts == 2)),
            })
        selected = [row for row in rows if row["layout"] == layout]
        totals[layout] = {
            "queries": len(selected),
            "boundary_crossings": sum(row["reference_boundary_crossings"] for row in selected),
            "one_crossing_segments": sum(row["one_crossing_segments"] for row in selected),
            "two_crossing_segments": sum(row["two_crossing_segments"] for row in selected),
            "elapsed_seconds": time.perf_counter() - started,
        }
        print(layout, totals[layout], flush=True)
        del points, oracle, counts
    for name, content in inputs.items():
        if (run_directory / name).read_bytes() != content:
            raise RuntimeError("input changed during audit: " + name)
    for name, content in sources.items():
        if (ROOT / name).read_bytes() != content:
            raise RuntimeError("source changed during audit: " + name)
    output = run_directory / "geometric/verification"
    output.mkdir(parents=True, exist_ok=True)
    counts_path = output / "full_curve_counts.csv"
    with counts_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    mismatches = [row for row in rows if row["recorded_error"] or row["analytical_error"]]
    report = {
        "status": "failed" if mismatches else "passed",
        "reference": "exact integer finite-side intersections of every full-grid successor segment",
        "corner_rule": "true entry/exit counts once; tangency counts zero",
        "grid_side": 1 << p, "segments_per_curve": (1 << (2 * p)) - 1,
        "queries": len(queries), "compared_pairs": len(rows),
        "segment_query_pairs": len(rows) * ((1 << (2 * p)) - 1),
        "python": platform.python_version(), "numpy": np.__version__,
        "small_rational_preflight": preflight, "layout_totals": totals,
        "mismatches": mismatches,
        "input_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in inputs.items()},
        "source_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in sources.items()},
        "native_crossing_backend": native_backend,
        "counts_sha256": hashlib.sha256(counts_path.read_bytes()).hexdigest(),
    }
    (output / "full_curve_audit.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    if mismatches:
        raise AssertionError(f"{len(mismatches)} mismatched query/layout pairs; see {output}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    arguments = parser.parse_args()
    result = audit(arguments.run_directory)
    print(f"Verified {result['compared_pairs']} query/layout pairs; zero mismatches.")
