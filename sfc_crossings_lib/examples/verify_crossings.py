"""Write per-query evidence against independent and retained Python references."""

import argparse
import ast
import csv
from hashlib import sha256
import importlib
import itertools
import json
import math
from pathlib import Path
import random
import sys

from sfc_crossings import Curve, backend_info
from sfc_crossings import _reference as reference


REFERENCE_STATE_LIMIT = 8192


def verify(output, repository=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261008)
    mismatches, skipped, coverage, legacy = [], [], {}, []
    sources = {
        "sfc_crossings/_reference.py": sha256(Path(reference.__file__).read_bytes()).hexdigest(),
        "sfc_crossings/_api.py": sha256(Path(reference.__file__).with_name("_api.py").read_bytes()).hexdigest(),
        "examples/verify_crossings.py": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    rows_path = output / "counts.csv"
    with rows_path.open("w", newline="") as stream:
        fields = ("case_id", "configuration", "lower", "upper", "metric", "oracle",
                  "native", "reference", "error")
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        case_id = 0

        def compare(curve, query, metric, expected, oracle):
            nonlocal case_id
            operation = curve.count if metric == "crossings" else curve.boundary_intersections
            actual = operation(*query)
            row = {
                "case_id": case_id, "configuration": json.dumps(curve.configuration()),
                "lower": json.dumps(query[0]), "upper": json.dumps(query[1]),
                "metric": metric, "oracle": oracle, "native": str(actual),
                "reference": str(expected), "error": str(actual - expected),
            }
            writer.writerow(row)
            coverage[oracle] = coverage.get(oracle, 0) + 1
            case_id += 1
            if actual != expected:
                mismatches.append(row)

        for d in range(2, 7):
            bits = (2,) * d if d < 4 else (1,) * d
            curves = [Curve.z_order(bits), Curve.linear(bits), Curve.hilbert(bits[0], d)]
            sequence = [axis for axis in range(d) for _ in range(bits[axis])]
            rng.shuffle(sequence)
            curves.append(Curve.bmc(bits, sequence))
            for curve in curves:
                points = reference.path(curve)
                for _ in range(30):
                    intervals = [sorted(rng.sample(range((1 << p) + 1), 2)) for p in bits]
                    query = tuple(x[0] for x in intervals), tuple(x[1] for x in intervals)
                    for metric, oracle in (("crossings", reference.endpoint_count),
                                           ("boundary_intersections", reference.geometric_count)):
                        expected = oracle(curve, *query, points=points)
                        compare(curve, query, metric, expected, "exact_decoding_and_clipping")
            for p in (32, 64):
                side = 1 << p
                bits = tuple(p - axis for axis in range(d))
                sequence = [axis for axis, width in enumerate(bits) for _ in range(width)]
                rng.shuffle(sequence)
                high_curves = [Curve.z_order((p,) * d), Curve.linear((p,) * d),
                               Curve.bmc(bits, sequence)]
                for curve in high_curves:
                    queries = [
                        ((0,) * d, tuple(1 << width for width in curve.bits)),
                        ((1,) * d, tuple((1 << width) - 1 for width in curve.bits)),
                        ((0,) * (d - 1) + (1,),
                         tuple(1 << width for width in curve.bits[:-1]) + (2,)),
                    ]
                    for query in queries:
                        for metric in ("crossings", "boundary_intersections"):
                            expected = reference.structural_count(curve, *query, metric=metric)
                            compare(curve, query, metric, expected, "independent_binary_prefixes")
        if repository is not None:
            repository = Path(repository).resolve()
            sys.path.insert(0, str(repository))
            costs = importlib.import_module("tools.sfc_cost_2d")
            nd = importlib.import_module("tools.hilbert_cost_nd_reference")
            for name in ("tools/sfc_cost_2d.py", "tools/hilbert_cost_2d_reference.py",
                         "tools/hilbert_cost_nd_reference.py", "tools/cost_function.py"):
                sources[name] = sha256((repository / name).read_bytes()).hexdigest()
            for p in range(5):
                intervals = tuple(itertools.combinations(range((1 << p) + 1), 2))
                curves = (("ZC", Curve.z_order((p, p))), ("LEX", Curve.linear((p, p))),
                          ("HC", Curve.hilbert(p, 2)))
                for x, y in itertools.product(intervals, repeat=2):
                    query = (x[0], y[0]), (x[1], y[1])
                    for name, curve in curves:
                        compare(curve, query, "crossings",
                                costs.analytical_crossings_reference(p, name, query),
                                "retained_2d_crossings")
                        compare(curve, query, "boundary_intersections",
                                costs.analytical_boundary_intersections_reference(p, name, query),
                                "retained_2d_boundary_intersections")
                print(f"Completed exhaustive retained 2D comparisons at p={p}", flush=True)
            for d in range(2, 7):
                for p in (32, 64):
                    side = 1 << p
                    queries = [
                        ((0,) * d, (side,) * d),
                        ((0,) * (d - 1) + (1,), (side,) * (d - 1) + (2,)),
                        ((1,) * d, (2,) * d),
                        ((side // 3,) * d, (2 * side // 3,) * d),
                    ]
                    for order, flips in ((tuple(range(d)), 0),
                                         (tuple(reversed(range(d))), (1 << d) - 1)):
                        curve = Curve.hilbert(p, d, order, flips)
                        transform = nd.HilbertTransform(order, flips)
                        counter = nd.HilbertAnalyticalPatternND(p, d)
                        for query in queries:
                            try:
                                expected = counter.count(query, transform, max_states=REFERENCE_STATE_LIMIT)
                            except nd.StateLimitExceeded as error:
                                skipped.append({
                                    "configuration": curve.configuration(), "query": query,
                                    "oracle": "retained_nd_hilbert", "reason": str(error),
                                })
                                continue
                            compare(curve, query, "crossings", expected, "retained_nd_hilbert")
                    print(f"Completed bounded Hilbert comparisons at d={d}, p={p}", flush=True)
            # Load only the original arithmetic functions, not unrelated pandas/I/O dependencies.
            original = ast.parse((repository / "tools/cost_function.py").read_text())
            names = {
                "find_first_one_bit_position", "find_first_zero_bit_position",
                "calculate_rise_pattern", "calculate_drop_pattern",
                "calculate_in_out_zc_reference", "calculate_in_out_lc_reference",
            }
            functions = [node for node in original.body if isinstance(node, ast.FunctionDef) and node.name in names]
            namespace = {"ceil": math.ceil, "floor": math.floor, "pow_of_two": [1 << i for i in range(128)]}
            exec(compile(ast.Module(body=functions, type_ignores=[]),
                         str(repository / "tools/cost_function.py"), "exec"), namespace)
            for query in (((2, 2), (4, 5)), ((1, 1), (3, 3)), ((2, 2), (4, 4)),
                          ((1, 2), (2, 3))):
                inclusive = query[0], tuple(value - 1 for value in query[1])
                for name, curve, function in (
                    ("ZC", Curve.z_order((3, 3)), "calculate_in_out_zc_reference"),
                    ("Linear", Curve.linear((3, 3)), "calculate_in_out_lc_reference"),
                ):
                    legacy.append({
                        "curve": name, "literal_boundary_query": query,
                        "legacy_inclusive_cell_bounds": inclusive,
                        "native_crossings": str(curve.count(*query)),
                        "boundary_intersections": str(curve.boundary_intersections(*query)),
                        "excluded_pass_throughs": str(
                            (curve.boundary_intersections(*query) - curve.count(*query)) // 2
                        ),
                        "legacy_value": str(namespace[function](inclusive, bit_num=3)),
                        "legacy_function": function,
                        "comparison": "legacy estimate; equality is not assumed",
                    })
    report = {
        "status": "failed" if mismatches else "passed",
        "seed": 20261008, "backend": backend_info(), "coverage": coverage,
        "paired_results": sum(coverage.values()), "mismatches": mismatches,
        "crossing_semantics": "endpoint-membership-v1",
        "metric_contract": {
            "crossings": "adjacent endpoint membership changes; outside-to-outside contributes 0",
            "boundary_intersections": "separate geometric diagnostic, including 2 per outside passage",
        },
        "hilbert_reference_state_limit": REFERENCE_STATE_LIMIT,
        "skipped": skipped, "legacy_different_metrics": legacy,
        "reference_source_sha256": sources,
        "counts_sha256": sha256(rows_path.read_bytes()).hexdigest(),
        "scope": "finite correctness evidence, not exhaustive for large grids or a timing benchmark",
    }
    (output / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
    if mismatches:
        raise ArithmeticError(f"{len(mismatches)} mismatches; see {output / 'verification.json'}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repository", type=Path)
    arguments = parser.parse_args()
    report = verify(arguments.output, arguments.repository)
    print(f"Verified {report['paired_results']} paired results; "
          f"{len(report['skipped'])} explicitly skipped reference cases.")
