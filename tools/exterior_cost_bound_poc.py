"""All-position sparse-square bounds from HC/ZC exterior cost patterns.

The exterior certificate deletes query cells, so answer-containing nodes
must be charged separately, by k rather than ceil(k/B**t).
No manuscript or production-estimator changes are made by this runner.
"""

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from random import Random

from sfc_crossings import backend_info
from tools.cost_derived_bounds_poc import (
    cost_derived_bound, empty_half_square_data, half_square_theory, ordered_points,
)
from tools.hc_zc_bound_comparison_poc import explicit_reads, explicit_tree
from tools.hilbert_cost_2d_reference import D4_NAMES, _transform_point
from tools.rankspace_worstcase_poc import (
    ceil_div, independent_order, oracle_levels, oracle_visits, require, write_csv,
)
from tools.sfc_cost_2d import contains
from tools.sfc_mbr_partition_poc import region_mask, safe_partition, validate_query


def square_cut_upper(bits):
    if type(bits) is not int or not 0 <= bits <= 64:
        raise ValueError("precision must be an integer in [0,64]")
    return max(0, 12 * bits - 9)


def exterior_level_bounds(records, fanout, answer_upper, cuts):
    if (any(type(v) is not int for v in (records, fanout, answer_upper, cuts))
            or records < 1 or fanout < 2 or not 0 <= answer_upper <= records or cuts < 0):
        raise ValueError("invalid record count, fanout, answer upper bound, or cut count")
    total, capacity, levels = 1, fanout, []
    while capacity < records:
        value = min(ceil_div(records, capacity), answer_upper + cuts)
        levels.append({"capacity": capacity, "upper": value})
        total += value
        capacity *= fanout
    return {"tree_upper": total, "levels": levels}


def exterior_tree_bound(bits, curve, query, records, fanout, answer_upper=None):
    n = validate_query(bits, curve, query)
    if type(records) is not int or not 1 <= records <= n or any(b > records for b in query[1]):
        raise ValueError("query must lie in a nonempty occupied rank domain")
    if type(fanout) is not int or fanout < 2:
        raise ValueError("fanout must be an integer of at least two")
    widths = [b - a for a, b in zip(*query)]
    if answer_upper is None:
        answer_upper = min(widths)
    if (type(answer_upper) is not int
            or not max(0, sum(widths) - records) <= answer_upper <= min(widths)):
        raise ValueError("answer upper bound violates rank-permutation cardinality constraints")
    if not min(widths):
        return {"tree_upper": 0, "cuts": 0, "levels": [], "memo_states": 0}
    partition = safe_partition(bits, curve, query, exterior_only=True)
    bounds = exterior_level_bounds(records, fanout, answer_upper, partition["cuts"])
    return {**bounds, **partition}


def refined_cost_bound(bits, curve, query, fanout, answer_upper=None):
    old = cost_derived_bound(bits, curve, query, fanout, answer_upper)
    exterior = exterior_tree_bound(bits, curve, query, 1 << bits, fanout, answer_upper)
    require(len(old["levels"]) == len(exterior["levels"]), "tree-level mismatch")
    levels = []
    for a, b in zip(old["levels"], exterior["levels"]):
        require(a["capacity"] == b["capacity"], "level-capacity mismatch")
        levels.append({"capacity": a["capacity"], "upper": min(a["upper"], b["upper"])})
    root = int(all(a < b for a, b in zip(*query)))
    return {
        "tree_upper": root + sum(row["upper"] for row in levels),
        "previous_cost_upper": old["tree_upper"],
        "exterior_upper": exterior["tree_upper"],
        "exterior_cuts": exterior["cuts"], "memo_states": exterior["memo_states"], "levels": levels,
    }


def square_cover_profile(bits, query):
    """Independent geometric cover; never inspect either curve's path."""
    n = validate_query(bits, "HC", query)
    (x1, y1), (x2, y2) = query
    if not x2 - x1 == y2 - y1 > 0:
        raise ValueError("the all-position cover theorem requires a nonempty square")
    frontier, profile = [(0, 0, n)], []
    exterior_leaves, inside_leaves, internal = 0, 0, 0
    while frontier:
        following, split_count = [], 0
        for x, y, side in frontier:
            if x + side <= x1 or x >= x2 or y + side <= y1 or y >= y2:
                exterior_leaves += 1
                continue
            if x1 <= x and x + side <= x2 and y1 <= y and y + side <= y2:
                inside_leaves += 1
                continue
            active = sum((x < x1, x + side > x2, y < y1, y + side > y2))
            if active == 1:
                exterior_leaves += 1
                continue
            require(active >= 2 and side > 1, "unresolved unit cell")
            half = side // 2
            following.extend((x + dx, y + dy, half)
                             for dx, dy in itertools.product((0, half), repeat=2))
            split_count += 1
        profile.append(split_count)
        internal += split_count
        frontier = following
    require(profile[0] <= 1 and all(count <= 4 for count in profile[1:]),
            "more than four ambiguous squares at one depth")
    require(exterior_leaves + inside_leaves == 1 + 3 * internal, "quadtree leaf identity")
    cuts = max(0, exterior_leaves - 1)
    require(cuts <= 3 * internal <= square_cut_upper(bits), "square-cover cut upper")
    return {
        "cuts": cuts, "internal_cells": internal, "exterior_leaves": exterior_leaves,
        "inside_leaves": inside_leaves, "ambiguous_per_depth": profile,
    }


def decoded_exterior_cuts(order, query, *, optimize=False):
    masks = [region_mask(point, query) for point in order if not contains(point, query)]
    if not masks:
        return 0
    if optimize:
        if len(masks) > 16:
            raise ValueError("quadratic independent partition oracle is limited to 16 cells")
        minimum = [0] + [len(masks)] * len(masks)
        for end in range(1, len(masks) + 1):
            common = 31
            for start in range(end - 1, -1, -1):
                common &= masks[start]
                if not common:
                    break
                minimum[end] = min(minimum[end], minimum[start] + 1)
        return minimum[-1] - 1
    state, cuts = 31, 0
    for mask in masks:
        common = state & mask
        if common:
            state = common
        else:
            state, cuts = mask, cuts + 1
    return cuts


def verify_patterns(max_bits=3):
    if type(max_bits) is not int or not 0 <= max_bits <= 3:
        raise ValueError("decoded all-rectangle checks are limited to precision three")
    checks, optimum_checks, orientation_checks = 0, 0, 0
    for bits in range(max_bits + 1):
        n = 1 << bits
        intervals = [(a, b) for a in range(n) for b in range(a + 1, n + 1)]
        for curve in ("HC", "ZC"):
            order = independent_order(bits, curve)
            for (x1, x2), (y1, y2) in itertools.product(intervals, repeat=2):
                query = ((x1, y1), (x2, y2))
                actual = decoded_exterior_cuts(order, query)
                computed = safe_partition(bits, curve, query, exterior_only=True)
                require(actual == computed["cuts"], ("exterior composition", bits, curve, query))
                if bits <= 2:
                    require(actual == decoded_exterior_cuts(order, query, optimize=True),
                            "greedy versus independent optimal partition")
                    optimum_checks += 1
                checks += 1
    order = independent_order(2, "HC")
    for orientation in D4_NAMES:
        transformed = [_transform_point(orientation, 4, point) for point in order]
        for x1 in range(4):
            for x2 in range(x1 + 1, 5):
                for y1 in range(4):
                    for y2 in range(y1 + 1, 5):
                        query = ((x1, y1), (x2, y2))
                        expected = decoded_exterior_cuts(transformed, query, optimize=True)
                        actual = safe_partition(2, "HC", query, orientation, exterior_only=True)
                        require(actual["cuts"] == expected, "HC exterior root orientation")
                        orientation_checks += 1
    return {"decoded_rectangle_checks": checks, "independent_optimum_checks": optimum_checks,
            "hc_orientation_checks": orientation_checks}


def verify_square_positions(all_square_bits=4, half_square_bits=6):
    if (type(all_square_bits) is not int or type(half_square_bits) is not int
            or not 0 <= all_square_bits <= 4 or not all_square_bits <= half_square_bits <= 6):
        raise ValueError("bounded checks require all-square precision <=4 and half-square precision <=6")
    rows, placements = [], 0
    for bits in range(half_square_bits + 1):
        n = 1 << bits
        widths = range(1, n + 1) if bits <= all_square_bits else (n // 2,)
        for width in widths:
            maxima = {curve: {"cuts": -1} for curve in ("HC", "ZC")}
            count = 0
            for x, y in itertools.product(range(n - width + 1), repeat=2):
                query = ((x, y), (x + width, y + width))
                cover = square_cover_profile(bits, query)
                for curve in ("HC", "ZC"):
                    result = safe_partition(bits, curve, query, exterior_only=True)
                    require(result["cuts"] <= cover["cuts"] == result["generic_cell_cuts"],
                            ("geometric cover versus pattern certificate", bits, curve, query))
                    require(result["memo_states"] <= (200 if curve == "HC" else 25) * (bits + 1),
                            "normalized-state bound")
                    if result["cuts"] > maxima[curve]["cuts"]:
                        maxima[curve] = {"cuts": result["cuts"], "x": x, "y": y}
                    placements += 1
                count += 1
            for curve, maximum in maxima.items():
                rows.append({
                    "bits": bits, "grid_side": n, "width": width, "curve": curve,
                    "positions_exhausted": count, "observed_maximum_cuts": maximum["cuts"],
                    "proved_uniform_cut_upper": square_cut_upper(bits),
                    "witness_x": maximum["x"], "witness_y": maximum["y"],
                })
    return rows, placements


def verify_packed_trees(max_records=5):
    if type(max_records) is not int or not 1 <= max_records <= 5:
        raise ValueError("exhaustive rank-permutation checks are limited to five records")
    cases, zero_answers, nonzero_answers, incorrect_k_over_c = 0, 0, 0, None
    for records in range(1, max_records + 1):
        bits = (records - 1).bit_length()
        intervals = [(a, b) for a in range(records) for b in range(a + 1, records + 1)]
        queries = [((x1, y1), (x2, y2)) for (x1, x2), (y1, y2)
                   in itertools.product(intervals, repeat=2)]
        for curve in ("HC", "ZC"):
            keys = {p: i for i, p in enumerate(independent_order(bits, curve))}
            cuts = {q: safe_partition(bits, curve, q, exterior_only=True)["cuts"] for q in queries}
            for fanout in (2, 3, 4, 5):
                cache = {}
                for ys in itertools.permutations(range(records)):
                    points = sorted(enumerate(ys), key=keys.__getitem__)
                    root, levels = explicit_tree(points, fanout), oracle_levels(points, fanout)
                    for query in queries:
                        actual = explicit_reads(root, query)
                        require(actual == oracle_visits(levels, query), "independent actual tree reads")
                        k = sum(contains(p, query) for p in points)
                        for upper in set((k, min(b - a for a, b in zip(*query)))):
                            key = query, upper
                            if key not in cache:
                                cache[key] = exterior_level_bounds(records, fanout, upper, cuts[query])
                            require(actual <= cache[key]["tree_upper"],
                                    ("exterior bound failure", records, curve, fanout, ys, query, k))
                        if incorrect_k_over_c is None:
                            wrong = 1 + sum(min(ceil_div(records, row["capacity"]),
                                                ceil_div(k, row["capacity"]) + cuts[query])
                                            for row in cache[query, k]["levels"])
                            if actual > wrong:
                                incorrect_k_over_c = {
                                    "records": records, "bits": bits, "curve": curve, "fanout": fanout,
                                    "y_permutation": ys, "query": query, "answer_count": k,
                                    "exterior_cuts": cuts[query], "actual_reads": actual,
                                    "incorrect_upper": wrong,
                                }
                        cases += 1
                        zero_answers += k == 0
                        nonzero_answers += k > 0
    return {
        "exhaustive_packed_cases": cases, "zero_answer_cases": zero_answers,
        "nonzero_answer_cases": nonzero_answers,
        "counterexample_to_charging_answers_as_k_over_capacity": incorrect_k_over_c,
    }


def sparse_half_square_data(bits, query, answers, seed):
    ys = empty_half_square_data(bits, query, seed)
    n = 1 << bits
    if type(answers) is not int or not 0 <= answers <= n // 2:
        raise ValueError("answer count must be an integer in [0,N/2]")
    inside_x = range(query[0][0], query[1][0])
    outside_x = itertools.chain(range(query[0][0]), range(query[1][0], n))
    for _, x, outside in zip(range(answers), inside_x, outside_x):
        ys[x], ys[outside] = ys[outside], ys[x]
    require(len(set(ys)) == n and all(0 <= y < n for y in ys), "rank-permutation construction")
    require(sum(contains(p, query) for p in enumerate(ys)) == answers, "sparse construction count")
    return ys


def paired_study(max_bits=16):
    if type(max_bits) is not int or not 4 <= max_bits <= 16:
        raise ValueError("materialized studies require precision in [4,16]")
    rows = []
    for bits in (p for p in (4, 8, 12, 16) if p <= max_bits):
        n = 1 << bits
        starts = sorted({(0, 0), (1, 1), (n // 3, n // 5), (n // 2 - 1, n // 2 - 1)})
        for x, y in starts:
            query = ((x, y), (x + n // 2, y + n // 2))
            seed = 104729 + 100 * bits + x + 17 * y
            dense = list(range(n))
            Random(seed).shuffle(dense)
            families = [("sparse_" + str(k), sparse_half_square_data(bits, query, k, seed))
                        for k in (0, 1, bits)] + [("dense_control", dense)]
            for family, ys in families:
                for curve in ("HC", "ZC"):
                    points = ordered_points(bits, curve, ys)
                    root, levels = explicit_tree(points, 4), oracle_levels(points, 4)
                    actual = explicit_reads(root, query)
                    require(actual == oracle_visits(levels, query), "paired materialized tree oracles")
                    k = sum(contains(p, query) for p in points)
                    bound = refined_cost_bound(bits, curve, query, 4, k)
                    uniform = min(
                        exterior_level_bounds(n, 4, k, square_cut_upper(bits))["tree_upper"],
                        half_square_theory(bits, bits, curve, 4, k),
                    )
                    require(actual <= bound["tree_upper"] <= uniform, "all-position family ordering")
                    require(bound["tree_upper"] <= bound["previous_cost_upper"],
                            "refinement made the previous computed bound worse")
                    rows.append({
                        "bits": bits, "records": n, "fanout": 4, "curve": curve,
                        "query_x": x, "query_y": y, "width": n // 2,
                        "family": family, "seed": seed, "answer_count": k,
                        "actual_tree_reads": actual, "exterior_cuts": bound["exterior_cuts"],
                        "exterior_upper": bound["exterior_upper"],
                        "refined_cost_upper": bound["tree_upper"],
                        "previous_cost_upper": bound["previous_cost_upper"],
                        "all_position_theory_upper": uniform,
                        "prequery_refined_upper": refined_cost_bound(bits, curve, query, 4)["tree_upper"],
                        "source_numeric_upper": None,
                        "source_rate": "O(log_B N + sqrt(N/B) + k/B)",
                    })
    return rows


def high_precision_study(max_exponent=32):
    if type(max_exponent) is not int or not 1 <= max_exponent <= 32:
        raise ValueError("large-integer exponents must be in [1,32]")
    rows = []
    for h in range(1, max_exponent + 1):
        bits, n = 2 * h, 4 ** h
        query = ((n // 3, n // 5), (n // 3 + n // 2, n // 5 + n // 2))
        cover = square_cover_profile(bits, query)
        for k in (0, bits):
            for curve in ("HC", "ZC"):
                bound = refined_cost_bound(bits, curve, query, 4, k)
                uniform = exterior_level_bounds(n, 4, k, square_cut_upper(bits))["tree_upper"]
                require(bound["exterior_cuts"] <= cover["cuts"] <= square_cut_upper(bits),
                        "large-integer geometric certificate")
                require(bound["tree_upper"] <= uniform <= 26 * h * h,
                        "explicit all-position finite theorem")
                require(bound["memo_states"] <= (200 if curve == "HC" else 25) * (bits + 1),
                        "large-integer normalized-state bound")
                rows.append({
                    "h": h, "bits": bits, "records": n, "curve": curve, "answer_count": k,
                    "query_x": query[0][0], "query_y": query[0][1], "width": n // 2,
                    "exterior_cuts": bound["exterior_cuts"],
                    "cover_cuts": cover["cuts"], "uniform_cut_upper": square_cut_upper(bits),
                    "refined_cost_upper": bound["tree_upper"],
                    "previous_cost_upper": bound["previous_cost_upper"],
                    "exterior_theory_upper": uniform, "coarse_closed_form_upper": 26 * h * h,
                    "rate_ratio_upper_numerator": 52 * h * h,
                    "rate_ratio_upper_denominator": 2 ** h,
                    "source_numeric_upper": None, "source_rate_template": "h + 2**(h-1) + k/4",
                })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and (not args.output.is_dir() or any(args.output.iterdir())):
        parser.error("choose a new or empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    patterns = verify_patterns()
    positions, placement_checks = verify_square_positions()
    trees = verify_packed_trees()
    pairs, high = paired_study(), high_precision_study()
    for name, rows in (("position_maxima.csv", positions), ("paired_trees.csv", pairs),
                       ("high_precision.csv", high)):
        write_csv(args.output / name, rows)
    summary = {
        "claim": "Strict asymptotic bound refinement for both HC and ZC, with no square-alignment restriction",
        "uniform_quantifiers": (
            "N=4**h, B=4; every integer placement of a side-N/2 square; "
            "every rank-permutation dataset satisfying 0<=k<=log2(N); each of HC and ZC"
        ),
        "proved_tree_upper": "1+sum_{t=1}^{h-1} min(ceil(N/4**t), k+max(0,12*log2(N)-9)) <=26*h**2",
        "comparison": {
            "original": "Qi et al., PVLDB 11(5), 2018, Equation (1), Lemma 2, Section 3.4",
            "url": "https://www.vldb.org/pvldb/vol11/p621-qi.pdf",
            "source_rate_template": "h + 2**(h-1) + k/4",
            "ratio_proof": "new_tree_upper / source_rate_template <=52*h**2/2**h ->0",
            "source_numeric_upper": None,
            "mapping": "adding the same O(h) rank lookup preserves the little-o comparison",
            "not_claimed": "unconditional all-query strict dominance, numeric old constants, or runtime speedup",
        },
        "mechanism": (
            "Same HC orientation/ZC bit-prefix recursion as the exact cost method, "
            "composing exterior-mask transducers with query cells mapped to the identity"
        ),
        "answer_accounting": "answer-containing nodes are charged by k per level, not ceil(k/B**t)",
        "prequery_boundary": "replace k by a valid K on both sides; K=N/2 need not yield a strict improvement",
        "checks": {**patterns, **trees, "square_placement_curve_checks": placement_checks,
                   "materialized_paired_cases": len(pairs), "large_integer_cases": len(high)},
        "rollout": "Standalone evidence; no manuscript or production-adapter changes",
        "native_backend": backend_info(),
        "source_sha256": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in (
                "tools/exterior_cost_bound_poc.py", "tests/test_exterior_cost_bound_poc.py",
                "tools/sfc_mbr_partition_poc.py", "tools/cost_derived_bounds_poc.py",
                "tools/sfc_cost_2d.py", "tools/hilbert_cost_2d_reference.py",
                "tools/hc_zc_bound_comparison_poc.py", "tools/rankspace_worstcase_poc.py",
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
