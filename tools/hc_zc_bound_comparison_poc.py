"""Two-curve proof evidence: explicit scope, no invented rank-space constants.

The source's query-insensitive and query-sensitive claims are separate targets.
This runner retains both hard families and evaluates each on HC and ZC.
"""

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

from sfc_crossings import backend_info
from tools.hilbert_cost_2d_reference import hilbert_index_2d
from tools.rankspace_worstcase_poc import ceil_div, intersects, require, write_csv
from tools.sfc_cost_2d import morton_key
from tools.sfc_mbr_partition_poc import (
    partition_tree_bound, shifted_diagonal_reads, shifted_hc_lower_witnesses,
    singleton_worst_upper,
)


def family_parameters(exponent, name):
    if type(exponent) is not int or not 1 <= exponent <= 32:
        raise ValueError("exponent must be in [1,32]")
    n = 4 ** exponent
    s = (n - 1) // 3
    if name == "positive_shift":
        return n, 1, s, (s, 2 * s + 1), "HC"
    if name == "reflected_shift":
        return n, -1, s - 1, (2 * s, 2 * s + 1), "ZC"
    raise ValueError("unknown rank-permutation family")


def shifted_zc_lower_witnesses(exponent, level):
    if (type(exponent) is not int or type(level) is not int
            or not 1 <= level < exponent):
        raise ValueError("expected 1 <= level < exponent")
    capacity = 4 ** level
    witnesses = []
    for depth in range(1, max(0, exponent - level - 2) + 1):
        if depth % (capacity // 2) == 0:
            continue
        numerator = 7 * 4 ** exponent - 10 * 4 ** (exponent - depth - 1) + 6 * depth
        require(numerator % 9 == 0, "nonintegral ZC occupied prefix")
        boundary = numerator // 9
        require(boundary % capacity != 0, "ZC witness is block-aligned")
        witnesses.append({"depth": depth, "boundary_record_rank": boundary,
                          "group": boundary // capacity})
    return witnesses


def insensitive_column_reconstruction(exponent):
    """Our finite reconstruction of the insensitive argument; NOT Lemma 2."""
    if type(exponent) is not int or not 1 <= exponent <= 64:
        raise ValueError("exponent must be in [1,64]")
    n, total, rows = 4 ** exponent, 1, []
    for level in range(1, exponent):
        capacity = 4 ** level
        line = min(n // capacity, min(
            3 * (n // (1 << shift) - 1) + ceil_div(1 << shift, capacity)
            for shift in range(2 * exponent + 1)
        ))
        bound = min(n // capacity, 1 + 4 * line)
        rows.append({"level": level, "capacity": capacity, "line_upper": line,
                     "tree_level_upper": bound})
        total += bound
    return total, rows


def explicit_tree(points, fanout):
    """Literal FIFO packing followed by child-MBR traversal, not a level sum."""
    if not points or type(fanout) is not int or fanout < 2:
        raise ValueError("expected records and fanout >= 2")

    def parent(children, level):
        return {
            "box": (
                tuple(min(child["box"][0][i] for child in children) for i in (0, 1)),
                tuple(max(child["box"][1][i] for child in children) for i in (0, 1)),
            ),
            "children": children if level > 1 else [],
            "level": level,
        }

    queue = deque()
    for start in range(0, len(points), fanout):
        entries = [{"box": (p, tuple(v + 1 for v in p))} for p in points[start:start + fanout]]
        queue.append(parent(entries, 1))
    while len(queue) > 1:
        level, children = queue[0]["level"], []
        while queue and queue[0]["level"] == level and len(children) < fanout:
            children.append(queue.popleft())
        queue.append(parent(children, level + 1))
    return queue[0]


def explicit_reads(root, query):
    total, stack = 1, [root]
    while stack:
        node = stack.pop()
        if intersects(node["box"], query):
            for child in node["children"]:
                if intersects(child["box"], query):
                    total += 1
                    stack.append(child)
    return total


def materialized_family(exponent, name, curve):
    if type(exponent) is not int or not 1 <= exponent <= 8:
        raise ValueError("explicit datasets are limited to 65536 records")
    if curve not in ("HC", "ZC"):
        raise ValueError("expected HC or ZC")
    n, slope, shift, point, _ = family_parameters(exponent, name)
    key = ((lambda p: hilbert_index_2d(2 * exponent, *p)) if curve == "HC"
           else (lambda p: morton_key(2 * exponent, p)))
    points = sorted(((x, (slope * x + shift) % n) for x in range(n)), key=key)
    query = (point, tuple(v + 1 for v in point))
    require(not any(intersects((p, tuple(v + 1 for v in p)), query) for p in points),
            "family query has an answer")
    return points, query, explicit_tree(points, 4)


def verify_nonempty_area_controls(max_exponent=7):
    if type(max_exponent) is not int or not 4 <= max_exponent <= 8:
        raise ValueError("explicit rectangle controls require exponent in [4,8]")
    rows = []
    for exponent in range(4, max_exponent + 1):
        n, s = 4 ** exponent, (4 ** exponent - 1) // 3
        for name, curve in (("positive_shift", "HC"), ("reflected_shift", "ZC")):
            points, _, root = materialized_family(exponent, name, curve)
            query = (((s, 2 * s + 3), (s + 2, 2 * s + 5)) if curve == "HC"
                     else ((2 * s, 2 * s + 2), (2 * s + 2, 2 * s + 4)))
            require(not any(intersects((p, tuple(v + 1 for v in p)), query) for p in points),
                    "2x2 control must have no answer")
            lower = 1
            witness_fn = shifted_hc_lower_witnesses if curve == "HC" else shifted_zc_lower_witnesses
            for level in range(1, exponent):
                capacity = 4 ** level
                groups = [w["group"] for w in witness_fn(exponent, level)]
                for group in groups:
                    records = points[group * capacity:(group + 1) * capacity]
                    lo = tuple(min(p[i] for p in records) for i in (0, 1))
                    hi = tuple(max(p[i] for p in records) + 1 for i in (0, 1))
                    require(all(lo[i] <= query[0][i] and query[1][i] <= hi[i] for i in (0, 1)),
                            "witness does not cover the full 2x2 control")
                lower += len(groups)
            actual = explicit_reads(root, query)
            require(lower <= actual, "2x2 lower bound violated")
            rows.append({"exponent": exponent, "records": n, "curve": curve,
                         "query": query, "answer_count": 0,
                         "certified_lower": lower, "actual_reads": actual})
    return rows


def paired_study(max_exponent=32, explicit_max=8):
    if type(max_exponent) is not int or not 1 <= max_exponent <= 32:
        raise ValueError("maximum exponent must be in [1,32]")
    if type(explicit_max) is not int or not 0 <= explicit_max <= 8:
        raise ValueError("explicit exponent limit must be in [0,8]")
    rows, all_witnesses = [], []
    for exponent in range(1, max_exponent + 1):
        upper = singleton_worst_upper(exponent)
        reconstructed, _ = insensitive_column_reconstruction(exponent)
        require(upper <= reconstructed, "insensitive reconstruction comparison failed")
        if exponent >= 3:
            require(upper < reconstructed, "claimed strict comparison failed")
        for family in ("positive_shift", "reflected_shift"):
            n, slope, shift, point, hard_curve = family_parameters(exponent, family)
            query = (point, tuple(v + 1 for v in point))
            for curve in ("HC", "ZC"):
                truth = shifted_diagonal_reads(2 * exponent, curve, shift, 4, point, slope=slope)
                require(truth["query_answer_count"] == 0, "query must have zero answers")
                computed = partition_tree_bound(2 * exponent, curve, query, n, 4)["tree_upper"]
                require(truth["tree_reads"] <= computed <= upper, "paired upper bound violated")
                explicit = None
                if exponent <= explicit_max:
                    _, _, root = materialized_family(exponent, family, curve)
                    explicit = explicit_reads(root, query)
                    require(explicit == truth["tree_reads"], "FIFO and implicit traversal disagree")
                lower = None
                if curve == hard_curve:
                    lower = 1
                    witness_fn = (shifted_hc_lower_witnesses if curve == "HC"
                                  else shifted_zc_lower_witnesses)
                    for level, actual in enumerate(truth["levels"], 1):
                        witnesses = witness_fn(exponent, level)
                        groups = [w["group"] for w in witnesses]
                        require(len(groups) == len(set(groups)), "duplicate witness node")
                        require(set(groups) <= set(actual["hit_groups"]), "witness node misses query")
                        j = max(0, exponent - level - 2)
                        divisor = actual["capacity"] if curve == "HC" else actual["capacity"] // 2
                        require(len(groups) == j - j // divisor, "lower-bound count formula mismatch")
                        lower += len(groups)
                        for witness in witnesses:
                            all_witnesses.append({
                                "exponent": exponent, "curve": curve, "family": family,
                                "level": level, "capacity": actual["capacity"], **witness,
                            })
                    require(lower <= truth["tree_reads"], "paired lower bound violated")
                rows.append({
                    "exponent": exponent, "bits": 2 * exponent, "records": n,
                    "fanout": 4, "curve": curve, "family": family,
                    "slope": slope, "shift": shift, "query": query, "answers": 0,
                    "actual_tree_reads": truth["tree_reads"],
                    "explicit_fifo_reads": explicit,
                    "actual_level_reads": [r["actual_reads"] for r in truth["levels"]],
                    "certified_family_lower": lower,
                    "computed_partition_upper": computed,
                    "all_position_singleton_upper": upper,
                    "insensitive_reconstructed_upper_not_Lemma2": reconstructed,
                    "source_query_sensitive_numeric_upper": None,
                })
    return rows, all_witnesses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("choose a new or empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    rows, witnesses = paired_study()
    controls = verify_nonempty_area_controls()
    write_csv(args.output / "paired_families.csv", rows)
    write_csv(args.output / "lower_witnesses.csv", witnesses)
    write_csv(args.output / "two_by_two_controls.csv", controls)
    summary = {
        "requested_target": "HC and ZC improvements over applicable original-paper bounds",
        "scope": "two dimensions, standard HC and x-low-bit ZC, ordinary MBR traversal",
        "achieved": [
            "Valid partition certificate pointwise no greater than existing full-cut bound",
            "Both singleton worst cases Theta((log N)^2), N=4^h and B=4",
            "O((log N)^2) refines the source's query-insensitive O(sqrt(N/B)) rate for this family",
            "Singleton bound strictly below explicit insensitive reconstruction for every h>=3",
        ],
        "not_achieved": "Dominance over source's stronger query-sensitive bound",
        "obstruction": "Independent HC and ZC Omega(h^2) families conflict with its O(h) specialization",
        "paired_cases": len(rows),
        "materialized_fifo_checks": sum(r["explicit_fifo_reads"] is not None for r in rows),
        "distinct_node_witness_checks": len(witnesses),
        "positive_area_controls": len(controls),
        "source_sensitive_numeric_series": None,
        "rollout": "No manuscript or production changes; source-level correction needs independent review",
        "primary_source": {
            "url": "https://www.vldb.org/pvldb/vol11/p621-qi.pdf",
            "pdf_sha256": "57625b9554699dfca988a6ee26dd66999aa90d31f3667b610f19154ca7143b89",
            "matched_sections": "3.1 ranks; 3.2 interleaving/packing; 3.3 conventional R-tree queries",
        },
        "native_backend": backend_info(),
        "source_sha256": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in (
                "tools/hc_zc_bound_comparison_poc.py", "tests/test_hc_zc_bound_comparison_poc.py",
                "tools/sfc_mbr_partition_poc.py", "tools/hilbert_cost_2d_reference.py",
                "tools/rankspace_worstcase_poc.py", "tools/sfc_cost_2d.py",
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
