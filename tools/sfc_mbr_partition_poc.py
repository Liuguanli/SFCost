"""Standalone multiscale MBR certificates; not a production cost estimator.

The finite generic comparator is a recursive-cell certificate, not an
instantiation of the published rank-space theorem's hidden constants.
"""

import argparse
import hashlib
import itertools
import json
from functools import lru_cache
from pathlib import Path
import statistics
import time

from tools.hilbert_cost_2d_reference import (
    CANONICAL_CHILDREN, COMPOSE_TRANSFORM, D4_NAMES, _transform_point,
)
from tools.rankspace_worstcase_poc import (
    ceil_div, full_tree_nodes, independent_order, oracle_levels, oracle_visits,
    require, write_csv,
)
from tools.sfc_cost_2d import full_cut_budget, rankspace_access_bounds


STATES = (1, 2, 4, 8, 5, 9, 6, 10, 16, 31)
STATE_INDEX = {state: index for index, state in enumerate(STATES)}
IDENTITY = tuple((state, 0) for state in STATES)
HC_CHILDREN = {
    orientation: tuple(
        (_transform_point(orientation, 2, quadrant),
         COMPOSE_TRANSFORM[orientation, child_orientation])
        for quadrant, child_orientation in CANONICAL_CHILDREN
    )
    for orientation in D4_NAMES
}


def validate_query(bits, curve, query):
    if type(bits) is not int or not 0 <= bits <= 64 or curve not in ("HC", "ZC"):
        raise ValueError("expected 0..64 bits and HC or ZC")
    if len(query) != 2 or any(len(point) != 2 for point in query):
        raise ValueError("expected a two-dimensional query")
    n = 1 << bits
    if any(type(a) is not int or type(b) is not int or not 0 <= a <= b <= n
           for a, b in zip(*query)):
        raise ValueError("invalid half-open query bounds")
    return n


def region_mask(point, query):
    (x1, y1), (x2, y2) = query
    x, y = point
    mask = (1 if x < x1 else 2 if x >= x2 else 0)
    mask |= (4 if y < y1 else 8 if y >= y2 else 0)
    return mask or 16


def clipped_child(rect, quadrant, side):
    x1, y1, x2, y2 = rect
    dx, dy = (coordinate * side for coordinate in quadrant)
    return tuple(min(side, max(0, value - offset))
                 for value, offset in zip((x1, y1, x2, y2), (dx, dy, dx, dy)))


def uniform_mask(rect, side):
    x1, y1, x2, y2 = rect
    mask = 0
    for a, b, left, right in ((x1, x2, 1, 2), (y1, y2, 4, 8)):
        if a == side:
            mask |= left
        elif b == 0:
            mask |= right
        elif (a, b) != (0, side):
            return None
    return mask or 16


def safe_partition(bits, curve, query, orientation="I", *, exterior_only=False):
    """Exact minimum cuts into inside-rectangle or common-halfspace segments.

    With exterior_only, delete inside cells before composing the patterns.
    That certificate bounds zero-answer nodes, not nodes containing answers.
    """
    n = validate_query(bits, curve, query)
    if orientation not in D4_NAMES or (curve == "ZC" and orientation != "I"):
        raise ValueError("unsupported root orientation")
    if type(exterior_only) is not bool:
        raise ValueError("exterior_only must be a boolean")
    if any(a == b for a, b in zip(*query)):
        raise ValueError("partition certificate requires a nonempty rectangle")

    @lru_cache(maxsize=None)
    def visit(depth, rect, state):
        side = 1 << depth
        mask = uniform_mask(rect, side)
        if exterior_only:
            if mask == 16:
                return IDENTITY, 0
            x1, y1, x2, y2 = rect
            active = (int(x1 > 0) | (int(x2 < side) << 1)
                      | (int(y1 > 0) << 2) | (int(y2 < side) << 3))
            if active and not active & (active - 1):
                mask = active
        if mask is not None:
            return tuple((incoming & mask, 0) if incoming & mask else (mask, 1)
                         for incoming in STATES), 1
        require(depth > 0, "a single grid cell must have one mask")
        half = side // 2
        children = (HC_CHILDREN[state] if curve == "HC" else
                    tuple((quadrant, "I") for quadrant in ((0, 0), (1, 0), (0, 1), (1, 1))))
        summary, leaves = IDENTITY, 0
        for quadrant, child_state in children:
            child_summary, child_leaves = visit(
                depth - 1, clipped_child(rect, quadrant, half), child_state,
            )
            summary = tuple(
                (child_summary[STATE_INDEX[end]][0],
                 count + child_summary[STATE_INDEX[end]][1])
                for end, count in summary
            )
            leaves += child_leaves
        x1, y1, x2, y2 = rect
        # The generic certificate may stop in any wholly external square,
        # even when its points have different (but compatible) region masks.
        if x1 == side or y1 == side or x2 == 0 or y2 == 0:
            leaves = 1
        return summary, leaves

    (x1, y1), (x2, y2) = query
    summary, leaves = visit(bits, (x1, y1, x2, y2), orientation)
    cuts = summary[STATE_INDEX[31]][1]
    generic_cuts = max(0, leaves - 1)
    require(cuts <= generic_cuts, "minimum partition exceeds a valid quadtree partition")
    return {
        "cuts": cuts,
        "generic_cell_cuts": generic_cuts,
        "memo_states": visit.cache_info().currsize,
        "grid_side": n,
    }


def enumerated_partition(order, query):
    """Independent grid-scan witness; each stored interval has one common mask."""
    state, start, intervals = 31, 0, []
    for index, point in enumerate(order):
        mask = region_mask(point, query)
        if state & mask:
            state &= mask
        else:
            intervals.append((start, index, state))
            start, state = index, mask
    intervals.append((start, len(order), state))
    return intervals


def certificate_scales(bits, curve, query, records):
    n = validate_query(bits, curve, query)
    if type(records) is not int or not 1 <= records <= n:
        raise ValueError("record count must be between one and grid side")
    if any(b > records for b in query[1]):
        raise ValueError("query must lie in the occupied rank domain")
    if any(a == b for a, b in zip(*query)):
        return []
    scales = []
    for shift in range(bits + 1):
        side = 1 << shift
        lower = tuple(a // side for a in query[0])
        upper = tuple(ceil_div(b, side) for b in query[1])
        partition = safe_partition(bits - shift, curve, (lower, upper))
        rank_budget = min(
            min(records, b * side) - a * side for a, b in zip(lower, upper)
        )
        scales.append({
            "tile_side": side,
            "coarse_query": (lower, upper),
            "rank_budget": rank_budget,
            **partition,
        })
    return scales


def bounds_from_scales(records, fanout, scales):
    if type(records) is not int or records < 1 or type(fanout) is not int or fanout < 2:
        raise ValueError("expected positive record count and fanout >= 2")
    if not scales:
        return {"tree_upper": 0, "generic_cell_upper": 0, "levels": []}
    total, generic_total, capacity, levels = 1, 1, fanout, []
    while capacity < records:
        cap = ceil_div(records, capacity)
        candidate = min(scales, key=lambda row: (
            ceil_div(row["rank_budget"], capacity) + row["cuts"], row["tile_side"],
        ))
        generic = min(cap, min(
            ceil_div(row["rank_budget"], capacity) + row["generic_cell_cuts"]
            for row in scales
        ))
        value = min(cap, ceil_div(candidate["rank_budget"], capacity) + candidate["cuts"])
        require(value <= generic, "pattern certificate exceeds generic comparator")
        levels.append({"capacity": capacity, "upper": value, "generic_upper": generic,
                       "tile_side": candidate["tile_side"], "cuts": candidate["cuts"],
                       "rank_budget": candidate["rank_budget"]})
        total += value
        generic_total += generic
        capacity *= fanout
    return {"tree_upper": total, "generic_cell_upper": generic_total, "levels": levels}


def partition_tree_bound(bits, curve, query, records, fanout):
    return bounds_from_scales(records, fanout, certificate_scales(bits, curve, query, records))


def verify_partitions(max_bits=3):
    checks, orientations, max_states = 0, 0, 0
    for curve in ("HC", "ZC"):
        for bits in range(max_bits + 1):
            n = 1 << bits
            order = independent_order(bits, curve)
            for x1 in range(n):
                for x2 in range(x1 + 1, n + 1):
                    for y1 in range(n):
                        for y2 in range(y1 + 1, n + 1):
                            query = ((x1, y1), (x2, y2))
                            result = safe_partition(bits, curve, query)
                            intervals = enumerated_partition(order, query)
                            require(result["cuts"] == len(intervals) - 1,
                                    ("partition mismatch", bits, curve, query))
                            require(result["cuts"] <= full_cut_budget(bits, curve, query),
                                    "finest certificate must dominate full-cut budget")
                            for start, end, mask in intervals:
                                require(all(region_mask(point, query) & mask == mask
                                            for point in order[start:end]),
                                        "invalid common-halfspace witness")
                            max_states = max(max_states, result["memo_states"])
                            checks += 1
    order = independent_order(2, "HC")
    for orientation in D4_NAMES:
        transformed = [_transform_point(orientation, 4, point) for point in order]
        for query in (((0, 0), (1, 1)), ((1, 1), (3, 4)), ((0, 1), (4, 3))):
            result = safe_partition(2, "HC", query, orientation)
            require(result["cuts"] == len(enumerated_partition(transformed, query)) - 1,
                    "root orientation mismatch")
            orientations += 1
    return {"all_rectangle_checks": checks, "orientation_checks": orientations,
            "largest_memo_states": max_states}


def verify_rank_permutations(max_records):
    cases, summaries, cached_scales = 0, [], {}
    for records in range(2, max_records + 1):
        bits = (records - 1).bit_length()
        queries = [((x1, y1), (x2, y2))
                   for x1 in range(records) for x2 in range(x1 + 1, records + 1)
                   for y1 in range(records) for y2 in range(y1 + 1, records + 1)]
        for curve in ("HC", "ZC"):
            keys = {point: index for index, point in enumerate(independent_order(bits, curve))}
            for query in queries:
                cached_scales[curve, query] = certificate_scales(bits, curve, query, records)
            for fanout in range(2, min(records, 4) + 1):
                bounds, families = {}, {}
                for query in queries:
                    value = bounds_from_scales(records, fanout, cached_scales[curve, query])
                    direct = rankspace_access_bounds(bits, curve, query, records, fanout)["tree_upper"]
                    require(value["tree_upper"] <= direct, "full-cut dominance violation")
                    shape = tuple(b - a for a, b in zip(*query))
                    family = families.setdefault(shape, {
                        "records": records, "curve": curve, "fanout": fanout,
                        "width": shape[0], "height": shape[1],
                        "actual_worst_reads": -1, "certificate_worst_upper": 0,
                        "generic_cell_worst_upper": 0, "full_cut_worst_upper": 0,
                        "full_tree_nodes": full_tree_nodes(records, fanout),
                        "rankspace_numeric_upper": None,
                    })
                    family["certificate_worst_upper"] = max(
                        family["certificate_worst_upper"], value["tree_upper"])
                    family["generic_cell_worst_upper"] = max(
                        family["generic_cell_worst_upper"], value["generic_cell_upper"])
                    family["full_cut_worst_upper"] = max(family["full_cut_worst_upper"], direct)
                    bounds[query] = value["tree_upper"], family
                for ys in itertools.permutations(range(records)):
                    points = sorted(enumerate(ys), key=keys.__getitem__)
                    levels = oracle_levels(points, fanout)
                    for query in queries:
                        actual = oracle_visits(levels, query)
                        bound, family = bounds[query]
                        require(actual <= bound, ("node bound violation", records, curve,
                                                  fanout, ys, query, actual, bound))
                        if actual > family["actual_worst_reads"]:
                            family["actual_worst_reads"] = actual
                            family["witness_y_permutation"] = ys
                            family["witness_query"] = query
                        cases += 1
                summaries.extend(families.values())
    return summaries, cases


def larger_data_study():
    from tools.hilbert_face_bounds_poc import access_study

    rows, cache = access_study(), {}
    for row in rows:
        query = ((row["x"], row["y"]), (row["x"] + row["size"], row["y"] + row["size"]))
        key = row["curve"], query
        if key not in cache:
            scales = certificate_scales(row["bits"], row["curve"], query, row["records"])
            cache[key] = bounds_from_scales(row["records"], row["fanout"], scales)
        bound = cache[key]
        require(row["ground_truth_node_reads"] <= bound["tree_upper"]
                <= row["calculated_query_upper"], ("larger-data bound violation", row))
        row["partition_tree_upper"] = bound["tree_upper"]
        row["generic_cell_tree_upper"] = bound["generic_cell_upper"]
        row["partition_level_choices"] = bound["levels"]
    return rows


def high_precision_study():
    rows = []
    for bits in (8, 16, 32, 64):
        n = 1 << bits
        for curve in ("HC", "ZC"):
            for width in (1, max(1, n // 16), n // 2):
                a = n // 3
                query = ((a, a), (a + width, a + width))
                start = time.perf_counter()
                scales = certificate_scales(bits, curve, query, n)
                bound = bounds_from_scales(n, 16, scales)
                elapsed = time.perf_counter() - start
                states = max(row["memo_states"] for row in scales)
                require(states <= 200 * (bits + 1), "normalized-state count exceeds proof budget")
                rows.append({
                    "bits": bits, "curve": curve, "width": width, "query": query,
                    "tree_upper": bound["tree_upper"], "generic_cell_upper": bound["generic_cell_upper"],
                    "maximum_scale_memo_states": states,
                    "formula_evaluation_seconds_not_benchmark": elapsed,
                })
    return rows


def shifted_diagonal_reads(bits, curve, shift, fanout, point, *, slope=1):
    """Exact sparse traversal for y=(slope*x+shift) mod 2**bits, slope +/-1."""
    n = validate_query(bits, curve, (point, tuple(v + 1 for v in point)))
    if type(shift) is not int or not 0 <= shift < n:
        raise ValueError("invalid cyclic rank shift")
    if type(fanout) is not int or fanout < 2:
        raise ValueError("fanout must be at least two")
    if type(slope) is not int or slope not in (-1, 1):
        raise ValueError("slope must be +1 or -1")

    @lru_cache(maxsize=None)
    def geometry(x, y, side):
        pieces = []
        for wrap in (0, n):
            if slope == 1:
                lo = max(x, y - shift + wrap)
                hi = min(x + side, y + side - shift + wrap)
                lower_y, upper_y = lo + shift - wrap, hi + shift - wrap
            else:
                lo = max(x, shift + wrap - y - side + 1)
                hi = min(x + side, shift + wrap - y + 1)
                lower_y, upper_y = shift + wrap - hi + 1, shift + wrap - lo + 1
            if lo < hi:
                pieces.append((lo, hi, lower_y, upper_y))
        if not pieces:
            return 0, None
        return sum(b - a for a, b, _, _ in pieces), (
            (min(a for a, _, _, _ in pieces), min(c for _, _, c, _ in pieces)),
            (max(b for _, b, _, _ in pieces), max(d for _, _, _, d in pieces)),
        )

    def children(x, y, side, orientation, offset):
        half = side // 2
        sequence = (HC_CHILDREN[orientation] if curve == "HC" else
                    tuple((q, "I") for q in ((0, 0), (1, 0), (0, 1), (1, 1))))
        result = []
        for (dx, dy), child_orientation in sequence:
            cx, cy = x + dx * half, y + dy * half
            count, _ = geometry(cx, cy, half)
            result.append((cx, cy, half, child_orientation, offset, count))
            offset += count
        return result

    def range_box(start, end):
        def visit(x, y, side, orientation, offset, count):
            if end <= offset or offset + count <= start or not count:
                return None
            if start <= offset and offset + count <= end:
                return geometry(x, y, side)[1]
            require(side > 1, "partially selected single record")
            boxes = [box for child in children(x, y, side, orientation, offset)
                     if (box := visit(*child)) is not None]
            require(bool(boxes), "nonempty record interval has no child box")
            return (
                tuple(min(box[0][i] for box in boxes) for i in (0, 1)),
                tuple(max(box[1][i] for box in boxes) for i in (0, 1)),
            )
        return visit(0, 0, n, "I", 0, n)

    boundaries, occupied_index = set(), None
    node = (0, 0, n, "I", 0, n)
    while node[5]:
        x, y, side, orientation, offset, _ = node
        if side == 1:
            occupied_index = offset
            break
        child_nodes = children(x, y, side, orientation, offset)
        boundaries.update(child[4] for child in child_nodes[1:] if 0 < child[4] < n)
        node = next(child for child in child_nodes
                    if child[0] <= point[0] < child[0] + child[2]
                    and child[1] <= point[1] < child[1] + child[2])
    total, capacity, levels = 1, fanout, []
    while capacity < n:
        candidates = {offset // capacity for offset in boundaries if offset % capacity}
        if occupied_index is not None:
            candidates.add(occupied_index // capacity)
        hits = []
        for group in sorted(candidates):
            box = range_box(group * capacity, min((group + 1) * capacity, n))
            if all(box[0][axis] <= point[axis] < box[1][axis] for axis in (0, 1)):
                hits.append(group)
        levels.append({"capacity": capacity, "actual_reads": len(hits), "hit_groups": hits})
        total += len(hits)
        capacity *= fanout
    return {"tree_reads": total, "levels": levels,
            "query_record_index": occupied_index,
            "query_answer_count": int(occupied_index is not None)}


def shifted_hc_lower_witnesses(exponent, level):
    """Certified false-positive groups for N=4**exponent and capacity=4**level."""
    if (type(exponent) is not int or type(level) is not int
            or not 1 <= level < exponent):
        raise ValueError("expected 1 <= level < exponent")
    capacity = 4 ** level
    witnesses = []
    for depth in range(1, max(0, exponent - level - 2) + 1):
        if depth % capacity == 0:
            continue
        numerator = 4 ** (exponent + 1) - 7 * 4 ** (exponent - depth - 1) - 3 * depth
        require(numerator % 9 == 0, "nonintegral occupied prefix")
        boundary = numerator // 9
        require(boundary % capacity != 0, "claimed false-positive boundary is block-aligned")
        witnesses.append({"depth": depth, "boundary_record_rank": boundary,
                          "group": boundary // capacity})
    return witnesses


def singleton_worst_upper(exponent):
    """All rank permutations/positions, N=4**exponent, B=4, HC or standard ZC."""
    if type(exponent) is not int or exponent < 1:
        raise ValueError("exponent must be a positive integer")
    return 1 + sum(min(4 ** r, 1 + 4 * r) for r in range(1, exponent))


def shifted_diagonal_study():
    rows = []
    for bits in range(2, 65, 2):
        n = 1 << bits
        shift = (n - 1) // 3
        point = (shift, 2 * shift + 1)
        for curve in ("HC", "ZC"):
            result = shifted_diagonal_reads(bits, curve, shift, 4, point)
            require(result["query_answer_count"] == 0, "stress query must be empty")
            query = (point, tuple(v + 1 for v in point))
            computed = partition_tree_bound(bits, curve, query, n, 4)["tree_upper"]
            lower, level_lowers = None, []
            if curve == "HC":
                lower = 1
                for level, actual in enumerate(result["levels"], 1):
                    witnesses = shifted_hc_lower_witnesses(bits // 2, level)
                    groups = [w["group"] for w in witnesses]
                    require(len(groups) == len(set(groups)), "witnesses reuse a packed node")
                    require(set(groups) <= set(actual["hit_groups"]), "lower-bound witness misses query")
                    j = max(0, bits // 2 - level - 2)
                    value = j - j // actual["capacity"]
                    require(value == len(groups) <= actual["actual_reads"],
                            "certified lower bound violated")
                    level_lowers.append(value)
                    lower += value
            rows.append({
                "bits": bits, "records": n, "curve": curve, "fanout": 4,
                "shift": shift, "point": point, "answer_count": result["query_answer_count"],
                "actual_tree_reads": result["tree_reads"],
                "actual_leaf_reads": result["levels"][0]["actual_reads"] if result["levels"] else 1,
                "level_reads": [row["actual_reads"] for row in result["levels"]],
                "certified_hc_tree_lower": lower,
                "certified_hc_level_lowers": level_lowers,
                "computed_partition_upper": computed,
                "all_data_all_position_singleton_upper": singleton_worst_upper(bits // 2),
                "status": "exact_implicit_dataset_oracle_not_materialized_IO",
            })
            require(result["tree_reads"] <= computed
                    <= rows[-1]["all_data_all_position_singleton_upper"],
                    "singleton worst-case upper violated")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-records", type=int, default=6, choices=range(2, 8))
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("choose a new or empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    partitions = verify_partitions()
    families, cases = verify_rank_permutations(args.max_records)
    access = larger_data_study()
    precision = high_precision_study()
    shifted = shifted_diagonal_study()
    write_csv(args.output / "all_data_shape_maxima.csv", families)
    write_csv(args.output / "larger_access.csv", access)
    write_csv(args.output / "high_precision.csv", precision)
    write_csv(args.output / "shifted_diagonal.csv", shifted)
    hc_access = [row for row in access if row["curve"] == "HC"]
    hc_ratios = [row["partition_tree_upper"] / row["ground_truth_node_reads"] for row in hc_access]
    from sfc_crossings import backend_info

    summary = {
        "status": "new_valid_certificate_and_HC_query_sensitive_model_obstruction",
        "partition_checks": partitions, "all_data_query_cases": cases,
        "all_data_shape_families": len(families), "larger_data_cases": len(access),
        "larger_strict_full_cut_improvements": sum(
            r["partition_tree_upper"] < r["calculated_query_upper"] for r in access),
        "larger_strict_generic_cell_improvements": sum(
            r["partition_tree_upper"] < r["generic_cell_tree_upper"] for r in access),
        "hc_partition_to_actual_median": statistics.median(hc_ratios),
        "hc_partition_to_actual_maximum": max(hc_ratios),
        "hc_partition_within_ten_percent": sum(r <= 1.1 for r in hc_ratios),
        "hc_cases": len(hc_access),
        "original_rankspace_numeric_comparator": None,
        "shifted_diagonal_cases": len(shifted),
        "hc_obstruction": "N=4**h, B=4, empty singleton query: certified MBR-read lower bound is Omega(h**2)",
        "singleton_worst_case": "Theta(h**2) for ordinary HC MBR traversal, N=4**h and B=4",
        "rollout": "standalone only; resolve HC extension/model conflict before claiming rank-space dominance",
        "native_backend": backend_info(),
        "source_sha256": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in (
                "tools/sfc_mbr_partition_poc.py", "tests/test_sfc_mbr_partition_poc.py",
                "tools/hilbert_cost_2d_reference.py", "tools/rankspace_worstcase_poc.py",
                "tools/hilbert_face_bounds_poc.py", "tools/sfc_cost_2d.py",
                "sfc_crossings_lib/src/sfc_crossings/_reference.py",
            )
        },
        "result_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in args.output.iterdir() if p.is_file()},
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
