"""Derive HC/ZC bounds from the existing exact local-cost evaluator.

Standalone evidence only; no manuscript or production-estimator rollout.
The source comparator is its published query-sensitive asymptotic rate,
not a numerical line obtained by assigning its hidden constant to one.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from random import Random

try:
    from sfc_crossings import backend_info
except Exception:
    def backend_info():
        return {"backend": "python-reference"}
import tools.sfc_cost_2d as _sfc2d
from tools.hc_zc_bound_comparison_poc import explicit_reads, explicit_tree
from tools.hilbert_cost_2d_reference import hilbert_index_2d
from tools.rankspace_worstcase_poc import (
    ceil_div, enumerated_cuts, independent_order, oracle_levels, oracle_visits,
    require, tree_from_cut_budget, write_csv,
)
from tools.sfc_cost_2d import contains, morton_key, validate_cost_query


def analytical_local_cost(p, curve, query):
    return _sfc2d.analytical_local_cost(p, curve, query)


def full_cut_budget(p, curve, query):
    return _sfc2d.full_cut_budget(p, curve, query)


def validate_bits(bits):
    if type(bits) is not int or not 0 <= bits <= 64:
        raise ValueError("precision must be an integer in [0,64]")
    return 1 << bits


def validate_cut(bits, axis, boundary):
    n = validate_bits(bits)
    if type(axis) is not int or axis not in (0, 1):
        raise ValueError("axis must be 0 or 1")
    if type(boundary) is not int or not 0 <= boundary <= n:
        raise ValueError("cut must be an integer inside the closed grid domain")
    return n


def cut_from_local_cost(bits, curve, axis, boundary):
    n = validate_cut(bits, axis, boundary)
    if curve not in ("HC", "ZC"):
        raise ValueError("expected HC or ZC")
    query = ((0, 0), (boundary, n) if axis == 0 else (n, boundary))
    end = (n - 1, 0) if curve == "HC" else (n - 1, n - 1)
    return (2 * analytical_local_cost(bits, curve, query)
            - contains((0, 0), query) - contains(end, query))


def zc_cut(bits, axis, boundary):
    n = validate_cut(bits, axis, boundary)
    if boundary in (0, n):
        return 0
    effective_side = n // (boundary & -boundary)
    return (2 if axis == 0 else 1) * effective_side - 1


def hc_cut_profile(bits, boundary):
    """Return X(b), Y(b), Y(N-b) from the canonical orientation recurrence."""
    n = validate_cut(bits, 0, boundary)
    if boundary in (0, n):
        return 0, 0, 0
    if boundary == n // 2:
        return 1, 2, 2
    x, y, reverse_y = hc_cut_profile(bits - 1, min(boundary, n - boundary))
    if boundary < n // 2:
        return x + y, 2 * x, 2 * reverse_y
    return x + y, 2 * reverse_y, 2 * x


def hc_odd_hull(bits):
    """Attainable corners of the exact rectangular hull in (X, X+Y)."""
    n = validate_bits(bits)
    if bits == 0:
        raise ValueError("an odd-cut profile requires positive precision")
    profiles = ((1, 2, 2, 1),)
    side = 2
    while side < n:
        images = {}
        for x, y, reverse_y, boundary in profiles:
            for row in ((x + y, 2 * x, 2 * reverse_y, boundary),
                        (x + y, 2 * reverse_y, 2 * x, 2 * side - boundary)):
                key = (row[0], row[0] + row[1])
                if key not in images or row[3] < images[key][3]:
                    images[key] = row
        xs = (min(k[0] for k in images), max(k[0] for k in images))
        sums = (min(k[1] for k in images), max(k[1] for k in images))
        corners = sorted(set(itertools.product(xs, sums)))
        require(all(corner in images for corner in corners), "unattained HC hull corner")
        profiles = tuple(images[corner] for corner in corners)
        side *= 2
    return profiles


def axis_maximum(bits, curve, axis):
    n = validate_cut(bits, axis, 0)
    if curve not in ("HC", "ZC"):
        raise ValueError("expected HC or ZC")
    if bits == 0:
        return 0, 0
    if curve == "ZC":
        return (2 if axis == 0 else 1) * n - 1, 1
    if axis == 1:
        return n, n - 1
    maximum = 1 if bits == 1 else (5 * n - 2 * (-1) ** bits) // 6
    witness = min(row[3] for row in hc_odd_hull(bits) if row[0] == maximum)
    return maximum, witness


def zc_pair_maximum(bits, axis, width):
    """Exact max of F(a)+F(a+width) over every allowed integer start."""
    n = validate_cut(bits, axis, 0)
    if type(width) is not int or not 1 <= width <= n:
        raise ValueError("width must be an integer in [1,2**bits]")
    factor = 2 if axis == 0 else 1
    if width == n:
        return 0, 0
    if width == n - 1:
        return factor * n - 1, 0
    if width % 2 == 0:
        return 2 * (factor * n - 1), 1
    return factor * n - 1 + factor * n // 2 - 1, 2


def half_square_maximum(bits, curve):
    """Exact worst full-cut budget over all half-square grid placements."""
    n = validate_bits(bits)
    if bits == 0 or curve not in ("HC", "ZC"):
        raise ValueError("expected positive precision and HC or ZC")
    if bits == 1:
        x, y, start = (1, 2, (0, 0)) if curve == "HC" else (3, 1, (0, 0))
    elif curve == "ZC":
        x, y, start = 4 * n - 2, 2 * n - 2, (1, 1)
    else:
        maximum, boundary = axis_maximum(bits, "HC", 0)
        x, y = 3 * n // 2, 2 * maximum
        start = (1, min(boundary, n - boundary))
    return {
        "vertical_pair_max": x, "horizontal_pair_max": y, "cut_budget": x + y,
        "witness": (start, (start[0] + n // 2, start[1] + n // 2)),
    }


def rounding_scales(bits, curve, query, answer_upper):
    n = validate_bits(bits)
    if curve not in ("HC", "ZC"):
        raise ValueError("expected HC or ZC")
    validate_cost_query(bits, curve, query)
    widths = tuple(query[1][a] - query[0][a] for a in (0, 1))
    lower = max(0, sum(widths) - n)
    if (type(answer_upper) is not int
            or not lower <= answer_upper <= min(widths)):
        raise ValueError("answer upper bound violates rank-permutation cardinality constraints")
    scales = []
    for shift in range(bits + 1):
        tile = 1 << shift
        coarse = (tuple(query[0][a] // tile for a in (0, 1)),
                  tuple(ceil_div(query[1][a], tile) for a in (0, 1)))
        expanded = tuple((coarse[1][a] - coarse[0][a]) * tile for a in (0, 1))
        shell = sum(expanded) - sum(widths)
        population = min(n, *expanded, answer_upper + shell)
        scales.append({
            "tile_side": tile, "coarse_bits": bits - shift, "coarse_query": coarse,
            "shell_upper": shell, "population_upper": population,
            "cut_budget": full_cut_budget(bits - shift, curve, coarse),
        })
    return scales


def cost_derived_bound(bits, curve, query, fanout, answer_upper=None):
    n = validate_bits(bits)
    if type(fanout) is not int or fanout < 2:
        raise ValueError("fanout must be an integer of at least two")
    if curve not in ("HC", "ZC"):
        raise ValueError("expected HC or ZC")
    validate_cost_query(bits, curve, query)
    widths = tuple(query[1][a] - query[0][a] for a in (0, 1))
    if answer_upper is None:
        answer_upper = min(widths)
    scales = rounding_scales(bits, curve, query, answer_upper)
    if not min(widths):
        return {"tree_upper": 0, "full_cut_tree_upper": 0, "levels": [],
                "cardinality_upper": 0, "certificate": "empty-query", "scales": scales}

    full_cut = tree_from_cut_budget(n, fanout, answer_upper, scales[0]["cut_budget"])
    (x1, y1), (x2, y2) = query
    halfspace = (
        y1 == 0 and y2 == n and (x1 == 0 or x2 == n)
        or x1 == 0 and x2 == n and (y1 == 0 or y2 == n)
    )
    certificate = "multiscale-cost"
    if halfspace and analytical_local_cost(bits, curve, query) == 1:
        end = (n - 1, 0) if curve == "HC" else (n - 1, n - 1)
        if contains((0, 0), query):
            certificate = "prefix-halfspace"
        elif contains(end, query):
            certificate = "suffix-halfspace"
        else:
            certificate = "single-run-halfspace"

    total, capacity, levels = 1, fanout, []
    while capacity < n:
        nodes = ceil_div(n, capacity)
        best = min(scales, key=lambda s: (
            min(nodes, ceil_div(s["population_upper"], capacity) + s["cut_budget"]),
            s["tile_side"],
        ))
        bound = min(nodes, ceil_div(best["population_upper"], capacity) + best["cut_budget"])
        if certificate == "prefix-halfspace":
            bound = min(bound, ceil_div(answer_upper, capacity))
        elif certificate == "suffix-halfspace":
            bound = min(bound, nodes - (n - answer_upper) // capacity)
        elif certificate == "single-run-halfspace":
            bound = min(bound, ceil_div(answer_upper - 1, capacity) + 1)
        levels.append({"level": len(levels) + 1, "capacity": capacity,
                       "node_cap": nodes, "upper": bound, "tile_side": best["tile_side"]})
        total += bound
        capacity *= fanout
    return {"tree_upper": total, "full_cut_tree_upper": full_cut, "levels": levels,
            "cardinality_upper": answer_upper, "certificate": certificate, "scales": scales}


def half_square_theory(bits, coarse_bits, curve, fanout, answer_upper):
    n = validate_bits(bits)
    validate_bits(coarse_bits)
    if not 1 <= coarse_bits <= bits:
        raise ValueError("expected 1 <= coarse precision <= grid precision")
    if type(answer_upper) is not int or not 0 <= answer_upper <= n // 2:
        raise ValueError("half-square answer upper bound must be in [0,N/2]")
    budget = half_square_maximum(coarse_bits, curve)["cut_budget"]
    aligned = tree_from_cut_budget(n, fanout, answer_upper, budget)
    scales = []
    for shift in range(bits + 1):
        tile, precision = 1 << shift, bits - shift
        if precision == 0:
            scales.append((n, 0))
        elif shift == 0:
            scales.append((answer_upper, half_square_maximum(bits, curve)["cut_budget"]))
        else:
            population = min(n, n // 2 + tile, answer_upper + 2 * tile)
            cuts = 2 * sum(axis_maximum(precision, curve, axis)[0] for axis in (0, 1))
            scales.append((population, cuts))
    unrestricted, capacity = 1, fanout
    while capacity < n:
        unrestricted += min(ceil_div(n, capacity), min(
            ceil_div(population, capacity) + cuts for population, cuts in scales))
        capacity *= fanout
    return min(aligned, unrestricted)


def verify_cost_identities(max_bits=12, oracle_bits=6):
    if not 1 <= oracle_bits <= max_bits <= 12:
        raise ValueError("expected 1 <= oracle_bits <= max_bits <= 12")
    checks, decoded_checks, pair_checks = 0, 0, 0
    for bits in range(max_bits + 1):
        n = 1 << bits
        for curve in ("HC", "ZC"):
            cuts = tuple(tuple(cut_from_local_cost(bits, curve, axis, b)
                               for b in range(n + 1)) for axis in (0, 1))
            if bits <= oracle_bits:
                decoded = enumerated_cuts(independent_order(bits, curve), n)
                require(cuts == decoded, ("decoded prefix costs", bits, curve))
                decoded_checks += 2 * (n + 1)
            for axis in (0, 1):
                require(max(cuts[axis]) == axis_maximum(bits, curve, axis)[0],
                        ("axis maximum", bits, curve, axis))
                for b, actual in enumerate(cuts[axis]):
                    formula = zc_cut(bits, axis, b) if curve == "ZC" else hc_cut_profile(bits, b)[axis]
                    require(actual == formula, ("pattern recurrence", bits, curve, axis, b))
                    checks += 1
                if bits:
                    maximum = max(cuts[axis][a] + cuts[axis][a + n // 2]
                                  for a in range(n // 2 + 1))
                    key = "vertical_pair_max" if axis == 0 else "horizontal_pair_max"
                    require(maximum == half_square_maximum(bits, curve)[key],
                            ("half-square pair maximum", bits, curve, axis))
                if curve == "ZC" and bits <= 8:
                    for width in range(1, n + 1):
                        maximum = max(cuts[axis][a] + cuts[axis][a + width]
                                      for a in range(n - width + 1))
                        require(maximum == zc_pair_maximum(bits, axis, width)[0],
                                ("ZC all-width maximum", bits, axis, width))
                        pair_checks += 1
    return {"native_cut_identity_checks": checks, "independent_decoded_cut_checks": decoded_checks,
            "zc_all_width_maximum_checks": pair_checks}


def maxima_evidence():
    axes, shapes, hulls = [], [], []
    for bits in range(1, 65):
        n = 1 << bits
        for x, y, reverse_y, boundary in hc_odd_hull(bits):
            require((x, y, reverse_y) == hc_cut_profile(bits, boundary), "HC hull witness")
            actual = (cut_from_local_cost(bits, "HC", 0, boundary),
                      cut_from_local_cost(bits, "HC", 1, boundary),
                      cut_from_local_cost(bits, "HC", 1, n - boundary))
            require(actual == (x, y, reverse_y), "native HC hull witness")
            hulls.append({"bits": bits, "boundary": boundary, "x_cut": x,
                          "y_cut": y, "reflected_y_cut": reverse_y})
        for curve in ("HC", "ZC"):
            for axis in (0, 1):
                value, boundary = axis_maximum(bits, curve, axis)
                actual = cut_from_local_cost(bits, curve, axis, boundary)
                require(value == actual, "axis-maximum witness")
                axes.append({"bits": bits, "grid_side": n, "curve": curve, "axis": axis,
                             "theoretical_maximum": value, "witness_boundary": boundary,
                             "computed_witness_cost": actual})
            shape = half_square_maximum(bits, curve)
            actual = full_cut_budget(bits, curve, shape["witness"])
            require(actual == shape["cut_budget"], "shape-maximum witness")
            shapes.append({"coarse_bits": bits, "coarse_side": n, "curve": curve,
                           "theoretical_maximum": shape["cut_budget"],
                           "computed_witness_cost": actual,
                           "witness_x": shape["witness"][0][0],
                           "witness_y": shape["witness"][0][1]})
    return axes, shapes, hulls


def verify_small_trees():
    cases, prefix_exact, suffix_exact = 0, 0, 0
    for bits in range(3):
        n = 1 << bits
        intervals = [(a, b) for a in range(n) for b in range(a + 1, n + 1)]
        queries = [((x1, y1), (x2, y2)) for (x1, x2), (y1, y2)
                   in itertools.product(intervals, repeat=2)]
        for curve in ("HC", "ZC"):
            keys = {p: i for i, p in enumerate(independent_order(bits, curve))}
            for fanout in (2, 3, 4, 5):
                bounds = {}
                for ys in itertools.permutations(range(n)):
                    points = sorted(enumerate(ys), key=keys.__getitem__)
                    root, levels = explicit_tree(points, fanout), oracle_levels(points, fanout)
                    for query in queries:
                        k = sum(contains(p, query) for p in points)
                        actual = explicit_reads(root, query)
                        require(actual == oracle_visits(levels, query), "independent packed traversal")
                        for count in set((k, min(query[1][a] - query[0][a] for a in (0, 1)))):
                            key = query, count
                            if key not in bounds:
                                bounds[key] = cost_derived_bound(bits, curve, query, fanout, count)
                            bound = bounds[key]
                            require(actual <= bound["tree_upper"] <= bound["full_cut_tree_upper"],
                                    ("invalid cost-derived upper", bits, curve, fanout, ys, query))
                        if bound["certificate"] in ("prefix-halfspace", "suffix-halfspace"):
                            require(actual == bound["tree_upper"], "non-exact endpoint halfspace")
                            prefix_exact += bound["certificate"] == "prefix-halfspace"
                            suffix_exact += bound["certificate"] == "suffix-halfspace"
                        cases += 1
    return {"exhaustive_packed_cases": cases, "prefix_halfspace_exact_cases": prefix_exact,
            "suffix_halfspace_exact_cases": suffix_exact}


def ordered_points(bits, curve, ys):
    validate_bits(bits)
    if curve not in ("HC", "ZC"):
        raise ValueError("expected HC or ZC")
    key = ((lambda p: hilbert_index_2d(bits, *p)) if curve == "HC"
           else (lambda p: morton_key(bits, p)))
    return sorted(enumerate(ys), key=key)


def empty_half_square_data(bits, query, seed):
    n = validate_bits(bits)
    if bits > 16:
        raise ValueError("materialized rank permutations are limited to 65536 records")
    validate_cost_query(bits, "HC", query)
    if any(query[1][a] - query[0][a] != n // 2 for a in (0, 1)) or bits == 0:
        raise ValueError("expected a half-side square")
    inside_x = range(query[0][0], query[1][0])
    outside_x = list(range(query[0][0])) + list(range(query[1][0], n))
    inside_y = list(range(query[0][1], query[1][1]))
    outside_y = list(range(query[0][1])) + list(range(query[1][1], n))
    rng = Random(seed)
    rng.shuffle(inside_y)
    rng.shuffle(outside_y)
    ys = [0] * n
    for xs, values in ((inside_x, outside_y), (outside_x, inside_y)):
        for x, y in zip(xs, values):
            ys[x] = y
    return ys


def paired_study(max_bits=16):
    if type(max_bits) is not int or not 4 <= max_bits <= 16:
        raise ValueError("materialized precision must be in [4,16]")
    rows, controls = [], []
    for bits in (p for p in (4, 8, 12, 16) if p <= max_bits):
        n = 1 << bits
        random_ys = list(range(n))
        Random(7103 + bits).shuffle(random_ys)
        for coarse_bits in (1, 2, 3):
            q, tile = 1 << coarse_bits, n >> coarse_bits
            starts = {(0, 0)}
            starts.update(half_square_maximum(coarse_bits, curve)["witness"][0]
                          for curve in ("HC", "ZC"))
            for start in sorted(starts):
                query = (tuple(v * tile for v in start),
                         tuple((v + q // 2) * tile for v in start))
                seed = 9109 + 100 * bits + 10 * start[0] + start[1]
                empty_ys = empty_half_square_data(bits, query, seed)
                for family, ys in (("empty_permutation", empty_ys), ("random_permutation", random_ys)):
                    for curve in ("HC", "ZC"):
                        points = ordered_points(bits, curve, ys)
                        root, levels = explicit_tree(points, 4), oracle_levels(points, 4)
                        actual = explicit_reads(root, query)
                        require(actual == oracle_visits(levels, query), "paired tree oracles")
                        k = sum(contains(p, query) for p in points)
                        require(family != "empty_permutation" or k == 0, "nonempty control")
                        computed = cost_derived_bound(bits, curve, query, 4, k)
                        theory = half_square_theory(bits, coarse_bits, curve, 4, k)
                        require(actual <= computed["tree_upper"] <= theory, "four-way ordering")
                        rows.append({
                            "bits": bits, "records": n, "fanout": 4, "curve": curve,
                            "coarse_bits": coarse_bits, "coarse_side": q, "tile_side": tile,
                            "query_x": query[0][0], "query_y": query[0][1],
                            "query_width": n // 2, "query_height": n // 2,
                            "family": family, "seed": seed if family == "empty_permutation" else 7103 + bits,
                            "answer_count": k, "actual_tree_reads": actual,
                            "computed_cost_upper": computed["tree_upper"],
                            "theoretical_family_upper": theory,
                            "prequery_cost_upper": cost_derived_bound(bits, curve, query, 4)["tree_upper"],
                            "actual_cut_budget": computed["scales"][0]["cut_budget"],
                            "family_cut_maximum": half_square_maximum(coarse_bits, curve)["cut_budget"],
                            "source_numeric_upper": None,
                            "source_rate": "O(log_B N + sqrt(N/B) + k/B)",
                        })
        queries = (((0, 0), (n // 2, n)), ((n // 2, 0), (n, n)),
                   ((0, 0), (n, n // 2)), ((0, n // 2), (n, n)))
        for curve in ("HC", "ZC"):
            points = ordered_points(bits, curve, random_ys)
            for fanout in (3, 4):
                root = explicit_tree(points, fanout)
                for query in queries:
                    bound = cost_derived_bound(bits, curve, query, fanout)
                    actual = explicit_reads(root, query)
                    require(actual <= bound["tree_upper"], "halfspace control")
                    if bound["certificate"] in ("prefix-halfspace", "suffix-halfspace"):
                        require(actual == bound["tree_upper"], "large exact halfspace")
                    controls.append({
                        "bits": bits, "curve": curve, "fanout": fanout, "query": str(query),
                        "actual_reads": actual, "computed_upper": bound["tree_upper"],
                        "certificate": bound["certificate"],
                    })
    return rows, controls


def rate_evidence():
    rows = []
    for exponent in range(1, 33):
        bits, n = 2 * exponent, 4 ** exponent
        for coarse_bits in sorted(set((1, min(2, bits), max(1, bits // 4)))):
            q, tile = 1 << coarse_bits, n >> coarse_bits
            for curve in ("HC", "ZC"):
                query = tuple(tuple(v * tile for v in end)
                              for end in half_square_maximum(coarse_bits, curve)["witness"])
                computed = cost_derived_bound(bits, curve, query, 4, 0)
                upper = half_square_theory(bits, coarse_bits, curve, 4, 0)
                require(computed["tree_upper"] <= upper, "high-precision family upper")
                if coarse_bits == 1:
                    require(upper == (3 * exponent - 2 if curve == "HC" else 4 * exponent - 3),
                            "root-quadrant closed form")
                rows.append({
                    "exponent_h": exponent, "records": n, "curve": curve, "coarse_side": q,
                    "alignment_tile_side": tile, "query_width": n // 2,
                    "number_of_aligned_placements": (q // 2 + 1) ** 2, "answer_count": 0,
                    "computed_cost_upper": computed["tree_upper"], "theoretical_family_upper": upper,
                    "source_numeric_upper": None,
                    "source_rate": "O(log_B N + sqrt(N/B))",
                })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("choose a new or empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    checks = {**verify_cost_identities(), **verify_small_trees()}
    axes, shapes, hulls = maxima_evidence()
    pairs, halfspaces = paired_study()
    rates = rate_evidence()
    for name, rows in (
        ("axis_maxima.csv", axes), ("shape_maxima.csv", shapes), ("hc_hull_witnesses.csv", hulls),
        ("paired_trees.csv", pairs), ("halfspace_controls.csv", halfspaces), ("theory_rates.csv", rates),
    ):
        write_csv(args.output / name, rows)
    summary = {
        "target": "Positive cost-derived HC and ZC refinement; not a source-error investigation",
        "proved": [
            "Exact HC/ZC full-axis-cut maxima from their respective cost-pattern recurrences",
            "Exact worst full-cut budgets for half-square windows on a declared alignment lattice",
            "Valid multiscale local-cost upper bounded by the existing full-cut adapter, with the same k/K",
            "O(k/B + q log_B N) on that family, versus the source's O(k/B + log_B N + sqrt(N/B)) rate",
            "Multiscale rounding also matches that source rate for every integer half-square translation",
            "Strictly smaller boundary rate when q log_B N = o(sqrt(N/B))",
            "Exact prefix/suffix halfspace reads from one local-cost cluster and packed-record arithmetic",
        ],
        "not_claimed": [
            "Strict improvement for every rectangle or every unconstrained translation",
            "Near-exact MBR reads merely because local/crossing cost is exact",
            "An execution-before-query win when replacing k by K erases the advantage",
            "A finite numerical source bound, a source error, or literature priority",
        ],
        "checks": {**checks, "axis_maximum_witnesses": len(axes), "shape_maximum_witnesses": len(shapes),
                   "hc_hull_witnesses": len(hulls), "paired_tree_cases": len(pairs),
                   "halfspace_controls": len(halfspaces), "large_integer_theory_cases": len(rates)},
        "comparison": {
            "source": "Qi et al., PVLDB 11(5), 621-634, 2018, Equation (1), Lemma 2, Section 3.4",
            "url": "https://www.vldb.org/pvldb/vol11/p621-qi.pdf",
            "source_numeric_upper": None, "curve_conventions": "canonical HC; ZC x bits in even positions",
            "records": "N rank-permutation records, not N**2 records", "fanout": "reported per case",
            "output_parameter": "k on both output-sensitive bounds; prequery uses K on both",
            "mapping": "tree reads exclude rank lookup; add the same O(log_B N) to either analysis",
        },
        "rollout": "Standalone proof of concept; no manuscript or production modifications",
        "native_backend": backend_info(),
        "source_sha256": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in (
                "tools/cost_derived_bounds_poc.py", "tests/test_cost_derived_bounds_poc.py",
                "tools/sfc_cost_2d.py", "tools/hilbert_cost_2d_reference.py",
                "tools/rankspace_worstcase_poc.py", "tools/hc_zc_bound_comparison_poc.py",
                "sfc_crossings_lib/src/sfc_crossings/_reference.py",
            )
        },
        "result_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in args.output.iterdir() if p.is_file()},
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), **summary["checks"]}, indent=2))


if __name__ == "__main__":
    main()
