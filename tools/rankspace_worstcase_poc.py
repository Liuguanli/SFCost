"""Standalone worst-case bound experiment; does not modify manuscript artifacts.

Run from the repository root:
  python -m tools.rankspace_worstcase_poc --output artifacts/rankspace-worstcase-poc

The finite comparator is our explicit HC strip envelope reconstructed from
the generic cell-count argument, NOT the original paper's numerical bound.
No rollout to the production estimator is performed by this experiment.
"""

import argparse
import csv
import hashlib
import itertools
import json
from pathlib import Path
from random import Random
import platform
import sys
import time

from sfc_crossings import Curve, backend_info
from sfc_crossings._reference import path
from tools.hilbert_cost_2d_reference import hilbert_index_2d
from tools.sfc_cost_2d import analytical_crossings, morton_key


def ceil_div(value, divisor):
    return (value + divisor - 1) // divisor


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def validate_tree(records, capacity, grid):
    if any(type(value) is not int for value in (records, capacity, grid)):
        raise ValueError("record count, capacity and grid must be integers")
    if grid < 1 or grid & (grid - 1) or not 1 <= records <= grid or capacity < 2:
        raise ValueError("expected power-of-two grid >= records >= 1 and capacity >= 2")


def strip_envelope(cells, refined):
    """Uniform HC category-change bound for a single coarse-grid strip."""
    if type(cells) is not int or cells < 1 or cells & (cells - 1):
        raise ValueError("strip length must be a positive power of two")
    if cells == 1:
        return 0
    if not refined:
        return 2 * cells
    return 2 if cells == 2 else 3 * cells // 2


def line_envelope(records, capacity, grid, refined):
    """Minimize the same dyadic strip argument for both finite comparators."""
    validate_tree(records, capacity, grid)
    node_cap = ceil_div(records, capacity)
    best, best_width = node_cap, grid
    width = 1
    while width <= grid:
        budget = strip_envelope(grid // width, refined)
        candidate = min(node_cap, budget + ceil_div(min(width, records), capacity))
        if candidate < best:
            best, best_width = candidate, width
        width *= 2
    return best, best_width


def tree_from_cut_budget(records, fanout, cardinality, budget):
    """Full-cut proof envelope with a specified answer-size upper bound."""
    if any(type(value) is not int for value in (records, fanout, cardinality, budget)):
        raise ValueError("tree-bound inputs must be integers")
    if records < 1 or fanout < 2 or not 0 <= cardinality <= records or budget < 0:
        raise ValueError("invalid tree-bound inputs")
    total, capacity = 1, fanout
    while capacity < records:
        total += min(ceil_div(records, capacity), ceil_div(cardinality, capacity) + budget)
        capacity *= fanout
    return total


def full_tree_nodes(records, fanout):
    return tree_from_cut_budget(records, fanout, records, records)


def shape_cut_count(records, width, height):
    return min(2, records - width) + min(2, records - height)


def shape_tree_envelope(records, fanout, grid, width, height, refined):
    """All positions/data, fixed shape; intentionally query-insensitive strip term."""
    validate_tree(records, fanout, grid)
    if any(type(value) is not int or not 1 <= value <= records for value in (width, height)):
        raise ValueError("query widths must be integers between one and record count")
    boundary_count = shape_cut_count(records, width, height)
    total, capacity = 1, fanout
    while capacity < records:
        line, _ = line_envelope(records, capacity, grid, refined)
        total += min(
            ceil_div(records, capacity),
            ceil_div(min(width, height), capacity) + boundary_count * line,
        )
        capacity *= fanout
    return total


def native_cuts(bits, curve):
    n = 1 << bits
    return tuple(
        tuple(analytical_crossings(
            bits, curve, ((0, 0), (boundary, n) if axis == 0 else (n, boundary)),
        ) for boundary in range(n + 1))
        for axis in (0, 1)
    )


def independent_order(bits, curve):
    config = (Curve.hilbert(bits=bits, dimensions=2) if curve == "HC"
              else Curve.z_order(bits=(bits, bits), axis_order=(1, 0)))
    return path(config, max_cells=1 << (2 * bits))


def enumerated_cuts(order, n):
    arrays = []
    for axis in (0, 1):
        difference = [0] * (n + 2)
        for a, b in zip(order, order[1:]):
            low, high = sorted((a[axis], b[axis]))
            if low != high:
                difference[low + 1] += 1
                difference[high + 1] -= 1
        total, cuts = 0, []
        for boundary in range(n + 1):
            total += difference[boundary]
            cuts.append(total)
        arrays.append(tuple(cuts))
    return tuple(arrays)


def strip_categories(order, axis, lower, upper):
    labels = [0 if point[axis] < lower else 2 if point[axis] >= upper else 1
              for point in order]
    return sum(a != b for a, b in zip(labels, labels[1:]))


def worst_full_cut(cuts, records, width, height):
    maxima, positions = [], []
    for axis, extent in enumerate((width, height)):
        values = [cuts[axis][start] + cuts[axis][start + extent]
                  for start in range(records - extent + 1)]
        maximum = max(values)
        maxima.append(maximum)
        positions.append(values.index(maximum))
    return sum(maxima), tuple(positions)


def verify_structural(max_bits):
    rows, checks = [], 0
    for bits in range(1, max_bits + 1):
        n = 1 << bits
        for curve in ("HC", "ZC"):
            order = independent_order(bits, curve)
            actual = enumerated_cuts(order, n)
            native = native_cuts(bits, curve)
            require(actual == native, ("native prefix mismatch", bits, curve))
            checks += 2 * (n + 1)
            for axis in (0, 1):
                # At width one, nonadjacent ZC jumps require a three-label count.
                counts = []
                for strip in range(n):
                    if curve == "HC":
                        value = native[axis][strip] + native[axis][strip + 1]
                    else:
                        low = (strip, 0) if axis == 0 else (0, strip)
                        high = (strip + 1, n) if axis == 0 else (n, strip + 1)
                        middle = analytical_crossings(bits, curve, (low, high))
                        value = (native[axis][strip] + native[axis][strip + 1] + middle) // 2
                    if bits <= 4:
                        require(value == strip_categories(order, axis, strip, strip + 1),
                                ("category transitions", bits, curve, axis, strip))
                        checks += 1
                    counts.append(value)
                maximum = max(counts)
                if curve == "HC":
                    require(maximum <= strip_envelope(n, True), ("HC strip bound", bits, axis))
                    if axis == 1:
                        require(maximum == strip_envelope(n, True), ("HC sharpness", bits))
                rows.append({
                    "bits": bits, "curve": curve, "axis": axis, "coarse_side": n,
                    "maximum_category_changes": maximum,
                    "witness_strip": counts.index(maximum),
                    "generic_hc_envelope": strip_envelope(n, False),
                    "refined_hc_envelope": strip_envelope(n, True),
                    "hc_envelope_applicable": curve == "HC",
                })
        hc = native_cuts(bits, "HC")
        width = 2
        while width <= n:
            coarse = native_cuts(bits - width.bit_length() + 1, "HC")
            for axis in (0, 1):
                require(hc[axis][::width] == coarse[axis], ("coarsening", bits, width, axis))
                checks += len(coarse[axis])
            width *= 2
    return rows, checks


def verify_templates():
    order = independent_order(2, "HC")
    minima, checked = [], 0
    for swap, flip_x, flip_y in itertools.product((False, True), repeat=3):
        transformed = []
        for a, b in order:
            x, y = (b, a) if swap else (a, b)
            transformed.append((3 - x if flip_x else x, 3 - y if flip_y else y))
        for axis in (0, 1):
            for coordinate in range(4):
                internal = sum(
                    a[axis] == b[axis] == coordinate
                    for a, b in zip(transformed, transformed[1:])
                )
                require(internal >= 1, ("4x4 template", swap, flip_x, flip_y, axis, coordinate))
                minima.append(internal)
                checked += 1
    return {"checks": checked, "minimum_internal_edges_per_row_or_column": min(minima)}


def verify_high_precision():
    rows = []
    for bits in (10, 16, 20, 32, 48, 64):
        n = 1 << bits
        values = [analytical_crossings(bits, "HC", ((0, 0), (n, b)))
                  for b in (n - 2, n - 1)]
        require(values == [n // 2, n], ("high-precision sharpness", bits, values))
        rows.append({"bits": bits, "witness_strip": n - 2,
                     "category_changes": sum(values), "sharp_upper": 3 * n // 2})
    return rows


def oracle_levels(points, fanout):
    """Build actual child-MBR nodes, independently of the bounding formulas."""
    current = [((x, y), (x + 1, y + 1)) for x, y in points]
    levels = []
    while True:
        parents = []
        for start in range(0, len(current), fanout):
            children = current[start:start + fanout]
            parents.append((
                tuple(min(box[0][axis] for box in children) for axis in (0, 1)),
                tuple(max(box[1][axis] for box in children) for axis in (0, 1)),
            ))
        levels.append(parents)
        if len(parents) == 1:
            return levels
        current = parents


def intersects(box, query):
    return all(max(box[0][axis], query[0][axis]) < min(box[1][axis], query[1][axis])
               for axis in (0, 1))


def oracle_visits(levels, query):
    # Ancestor MBRs contain child MBRs, so intersecting children are reachable.
    return 1 + sum(intersects(box, query) for level in levels[:-1] for box in level)


def verify_rank_permutations(max_records):
    cases, line_cases, maxima = 0, 0, {}
    for records in range(2, max_records + 1):
        bits = (records - 1).bit_length()
        grid = 1 << bits
        queries = [((x1, y1), (x2, y2))
                   for x1 in range(records) for x2 in range(x1 + 1, records + 1)
                   for y1 in range(records) for y2 in range(y1 + 1, records + 1)]
        for curve in ("HC", "ZC"):
            order = independent_order(bits, curve)
            keys = {point: index for index, point in enumerate(order)}
            cuts = native_cuts(bits, curve)
            for fanout in range(2, min(records, 4) + 1):
                bounds = {}
                for q in queries:
                    width, height = (q[1][axis] - q[0][axis] for axis in (0, 1))
                    budget = sum(cuts[axis][b] for axis in (0, 1)
                                 for b in (q[0][axis], q[1][axis]))
                    direct = tree_from_cut_budget(records, fanout, min(width, height), budget)
                    refined = (shape_tree_envelope(records, fanout, grid, width, height, True)
                               if curve == "HC" else None)
                    bounds[q] = (direct, refined, width, height)
                for ys in itertools.permutations(range(records)):
                    points = sorted(enumerate(ys), key=keys.__getitem__)
                    levels = oracle_levels(points, fanout)
                    if curve == "HC":
                        for t, level in enumerate(levels):
                            capacity = fanout ** (t + 1)
                            new, _ = line_envelope(records, capacity, grid, True)
                            old, _ = line_envelope(records, capacity, grid, False)
                            for axis in (0, 1):
                                for b in range(1, records):
                                    actual = sum(box[0][axis] < b < box[1][axis] for box in level)
                                    require(actual <= new <= old,
                                            ("line bound violation", records, fanout, ys, t, axis, b))
                                    line_cases += 1
                    for q, (direct, refined, width, height) in bounds.items():
                        actual = oracle_visits(levels, q)
                        require(actual <= direct, ("full-cut violation", records, curve, fanout, ys, q))
                        if refined is not None:
                            require(actual <= refined, ("refined violation", records, fanout, ys, q))
                        key = (records, curve, fanout, width, height)
                        if key not in maxima or actual > maxima[key]["actual_worst_tree_reads"]:
                            maxima[key] = {
                                "records": records, "curve": curve, "fanout": fanout,
                                "width": width, "height": height,
                                "actual_worst_tree_reads": actual,
                                "witness_y_permutation": ys, "witness_query": q,
                            }
                        cases += 1
    cut_cache = {}
    for row in maxima.values():
        records, curve, fanout = row["records"], row["curve"], row["fanout"]
        width, height = row["width"], row["height"]
        bits = (records - 1).bit_length()
        if (bits, curve) not in cut_cache:
            cut_cache[bits, curve] = native_cuts(bits, curve)
        budget, position = worst_full_cut(cut_cache[bits, curve], records, width, height)
        row["worst_full_cut_tree_upper"] = tree_from_cut_budget(
            records, fanout, min(width, height), budget)
        row["bound_maximizing_position"] = position
        row["generic_hc_tree_upper"] = (
            shape_tree_envelope(records, fanout, 1 << bits, width, height, False)
            if curve == "HC" else None)
        row["refined_hc_tree_upper"] = (
            shape_tree_envelope(records, fanout, 1 << bits, width, height, True)
            if curve == "HC" else None)
        row["full_tree_nodes"] = full_tree_nodes(records, fanout)
        require(row["actual_worst_tree_reads"] <= row["worst_full_cut_tree_upper"],
                ("maxima comparison", row))
    return list(maxima.values()), {"query_cases": cases, "line_cases": line_cases}


def verify_larger_data():
    """Seeded coverage supplements, but never replaces, exhaustive small cases."""
    seed, checked, nontrivial = 20261011, 0, 0
    rng = Random(seed)
    configurations = []
    for records in (31, 64, 257, 1024, 4096):
        bits = (records - 1).bit_length()
        grid = 1 << bits
        shuffled = list(range(records))
        rng.shuffle(shuffled)
        permutations = [list(range(records)), list(reversed(range(records))), shuffled]
        queries = [((0, 0), (records, records)), ((0, records - 2), (1, records - 1))]
        for _ in range(30):
            xs = sorted(rng.sample(range(records + 1), 2))
            ys = sorted(rng.sample(range(records + 1), 2))
            queries.append(((xs[0], ys[0]), (xs[1], ys[1])))
        for curve in ("HC", "ZC"):
            for fanout in (4, 16, 64):
                prepared = []
                for q in queries:
                    width, height = (q[1][axis] - q[0][axis] for axis in (0, 1))
                    cut_budget = sum(
                        analytical_crossings(bits, curve, (
                            (0, 0), (b, grid) if axis == 0 else (grid, b),
                        ))
                        for axis in (0, 1) for b in (q[0][axis], q[1][axis])
                    )
                    direct = tree_from_cut_budget(records, fanout, min(width, height), cut_budget)
                    refined = (shape_tree_envelope(records, fanout, grid, width, height, True)
                               if curve == "HC" else None)
                    prepared.append((q, direct, refined))
                for permutation_index, ys in enumerate(permutations):
                    points = sorted(
                        enumerate(ys),
                        key=(lambda point: hilbert_index_2d(bits, *point)) if curve == "HC"
                        else (lambda point: morton_key(bits, point)),
                    )
                    levels = oracle_levels(points, fanout)
                    largest_reads = 0
                    for q, direct, refined in prepared:
                        actual = oracle_visits(levels, q)
                        require(actual <= direct, ("seeded full-cut violation", records, curve, fanout, q))
                        if refined is not None:
                            require(actual <= refined, ("seeded HC violation", records, fanout, q))
                            nontrivial += refined < full_tree_nodes(records, fanout)
                        largest_reads = max(largest_reads, actual)
                        checked += 1
                    configurations.append({
                        "records": records, "curve": curve, "fanout": fanout,
                        "data": ("identity", "reverse", "seeded_permutation")[permutation_index],
                        "queries": len(queries), "largest_observed_reads": largest_reads,
                    })
    return {"seed": seed, "query_cases": checked, "nontrivial_hc_upper_cases": nontrivial,
            "configurations": configurations}


def finite_envelope_table():
    rows = []
    for bits in (6, 8, 10, 12, 16, 20, 32):
        n = 1 << bits
        for fanout in (2, 4, 16, 64, 256):
            if fanout > n:
                continue
            old, old_width = line_envelope(n, fanout, n, False)
            new, new_width = line_envelope(n, fanout, n, True)
            require(new <= old, ("envelope dominance", bits, fanout))
            for width, height in sorted({(1, 1), (n // 8, n // 8),
                                         (n // 2, n // 2), (1, n), (n, n)}):
                old_tree = shape_tree_envelope(n, fanout, n, width, height, False)
                new_tree = shape_tree_envelope(n, fanout, n, width, height, True)
                require(new_tree <= old_tree, ("tree envelope dominance", bits, fanout))
                rows.append({
                    "bits": bits, "records": n, "fanout": fanout,
                    "width": width, "height": height,
                    "generic_hc_line_upper": old, "refined_hc_line_upper": new,
                    "generic_dyadic_width": old_width, "refined_dyadic_width": new_width,
                    "generic_hc_tree_upper": old_tree, "refined_hc_tree_upper": new_tree,
                    "tree_reduction_fraction": (old_tree - new_tree) / old_tree,
                    "full_tree_nodes": full_tree_nodes(n, fanout),
                    "comparator": "reconstructed_generic_HC_strip_envelope_not_published_Lemma2",
                })
    return rows


def all_position_table(max_bits):
    rows = []
    for bits in range(2, max_bits + 1):
        n = 1 << bits
        shapes = sorted({(1, 1), (2, 2), (n // 4, n // 2), (n // 2, n // 2),
                         (n - 1, n - 1), (1, n), (n, n)})
        for curve in ("HC", "ZC"):
            cuts = native_cuts(bits, curve)
            for width, height in shapes:
                budget, position = worst_full_cut(cuts, n, width, height)
                for fanout in (2, 4, 16, 64):
                    if fanout > n:
                        continue
                    upper = tree_from_cut_budget(n, fanout, min(width, height), budget)
                    rows.append({
                        "bits": bits, "records": n, "curve": curve, "fanout": fanout,
                        "width": width, "height": height,
                        "positions_covered": (n - width + 1) * (n - height + 1),
                        "max_full_cut_budget": budget,
                        "witness_x": position[0], "witness_y": position[1],
                        "worst_full_cut_tree_upper": upper,
                        "full_tree_nodes": full_tree_nodes(n, fanout),
                        "refined_hc_tree_upper": (
                            shape_tree_envelope(n, fanout, n, width, height, True)
                            if curve == "HC" else None
                        ),
                    })
    return rows


def write_csv(destination, rows):
    if not rows:
        raise ValueError("refusing to write an empty result table")
    with destination.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-bits", type=int, default=8, choices=range(2, 11))
    parser.add_argument("--max-records", type=int, default=6, choices=range(2, 8))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result_paths = [args.output / name for name in (
        "strip_maxima.csv", "finite_envelopes.csv", "all_positions.csv",
        "exhaustive_actual_maxima.json", "larger_data.json", "summary.json",
    )]
    if any(p.exists() for p in result_paths):
        parser.error("result files already exist; choose a new output directory")
    start = time.monotonic()
    templates = verify_templates()
    structural, checks = verify_structural(args.max_bits)
    actual, oracle_counts = verify_rank_permutations(args.max_records)
    larger = verify_larger_data()
    high_precision = verify_high_precision()
    envelopes = finite_envelope_table()
    positions = all_position_table(args.max_bits)
    write_csv(result_paths[0], structural)
    write_csv(result_paths[1], envelopes)
    write_csv(result_paths[2], positions)
    result_paths[3].write_text(json.dumps(actual, indent=2) + "\n", encoding="utf-8")
    result_paths[4].write_text(json.dumps(larger, indent=2) + "\n", encoding="utf-8")
    one_cell = [r for r in positions if r["width"] == r["height"] == 1]
    summary = {
        "status": "proof_of_concept_not_production_rollout",
        "parameters": {"max_bits": args.max_bits, "max_records": args.max_records},
        "template_checks": templates, "structural_checks": checks,
        "exhaustive_oracle": oracle_counts, "actual_worst_case_groups": len(actual),
        "larger_data_cases": larger["query_cases"],
        "larger_data_nontrivial_hc_upper_cases": larger["nontrivial_hc_upper_cases"],
        "high_precision_sharpness_checks": high_precision,
        "all_position_families": len(positions),
        "one_cell_fullcut_saturations": sum(
            r["worst_full_cut_tree_upper"] == r["full_tree_nodes"] for r in one_cell),
        "one_cell_families": len(one_cell),
        "hc_tree_envelope_comparisons": len(envelopes),
        "hc_strict_tree_envelope_wins": sum(
            r["refined_hc_tree_upper"] < r["generic_hc_tree_upper"] for r in envelopes),
        "hc_largest_tree_envelope_reduction": max(r["tree_reduction_fraction"] for r in envelopes),
        "rollout_decision": {
            "standalone_hc_constant_refinement": "retain proof and expand parameter grid",
            "strongest_rankspace_theorem": "NOT established: original query-sensitive finite constants unresolved",
            "zc_extension": "NO: HC adjacency/template premise does not hold",
            "production_or_manuscript": "NO",
        },
        "elapsed_seconds": time.monotonic() - start,
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "native_backend": backend_info()},
        "source_sha256": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in ("tools/rankspace_worstcase_poc.py", "tools/sfc_cost_2d.py",
                         "sfc_crossings_lib/src/sfc_crossings/_reference.py",
                         "tools/hilbert_cost_2d_reference.py",
                         "tests/test_rankspace_worstcase_poc.py")
        },
        "result_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in result_paths[:-1]},
    }
    result_paths[-1].write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
