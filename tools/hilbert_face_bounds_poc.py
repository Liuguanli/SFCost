"""Axis-specific Hilbert face bounds and honest four-way comparison diagnostics.

All outputs are standalone artifacts. A missing rank-space numerical bound is
reported explicitly, never replaced by an asymptotic expression with constant 1.
"""

import argparse
import hashlib
import itertools
import json
from math import prod
from pathlib import Path
from random import Random
import statistics

from sfc_crossings import Curve, backend_info
from sfc_crossings._reference import path
from tools.hilbert_cost_2d_reference import HilbertAnalyticalPattern2D, hilbert_index_2d
from tools.rankspace_worstcase_poc import (
    oracle_levels, oracle_visits, require, shape_tree_envelope, write_csv,
)
from tools.sfc_cost_2d import morton_key, rankspace_access_bounds


class FaceOracle:
    """Independent decoded edges, indexed by axis and plane with prefix sums."""

    def __init__(self, bits, dimensions):
        if type(bits) is not int or not 1 <= bits <= 8 or dimensions not in (2, 3):
            raise ValueError("expected bits in [1,8] and dimensions 2 or 3")
        if bits * dimensions > 18:
            raise ValueError("enumeration limited to 262144 cells")
        self.bits, self.dimensions, self.n = bits, dimensions, 1 << bits
        self.curve = Curve.hilbert(bits=bits, dimensions=dimensions)
        self.order = path(self.curve, max_cells=1 << (bits * dimensions))
        self.edges = [[set() for _ in range(self.n + 1)] for _ in range(dimensions)]
        for a, b in zip(self.order, self.order[1:]):
            axes = [axis for axis in range(dimensions) if a[axis] != b[axis]]
            require(len(axes) == 1 and abs(a[axes[0]] - b[axes[0]]) == 1,
                    "face identity requires unit-neighbor Hilbert steps")
            axis = axes[0]
            self.edges[axis][max(a[axis], b[axis])].add(
                tuple(a[j] for j in range(dimensions) if j != axis))
        self.prefixes = []
        for planes in self.edges:
            prefix_planes = []
            for hits in planes:
                if dimensions == 2:
                    prefix = [0]
                    for t in range(self.n):
                        prefix.append(prefix[-1] + ((t,) in hits))
                else:
                    prefix = [[0] * (self.n + 1) for _ in range(self.n + 1)]
                    for x in range(self.n):
                        for y in range(self.n):
                            prefix[x + 1][y + 1] = (
                                prefix[x][y + 1] + prefix[x + 1][y] - prefix[x][y]
                                + ((x, y) in hits))
                prefix_planes.append(prefix)
            self.prefixes.append(prefix_planes)

    def count(self, axis, boundary, lower, upper):
        if type(axis) is not int or not 0 <= axis < self.dimensions:
            raise ValueError("invalid face normal axis")
        if type(boundary) is not int or not 0 <= boundary <= self.n:
            raise ValueError("invalid face boundary")
        if len(lower) != self.dimensions - 1 or len(upper) != self.dimensions - 1:
            raise ValueError("face must specify all tangential coordinates")
        if any(type(a) is not int or type(b) is not int or not 0 <= a <= b <= self.n
               for a, b in zip(lower, upper)):
            raise ValueError("invalid tangential interval")
        prefix = self.prefixes[axis][boundary]
        if self.dimensions == 2:
            return prefix[upper[0]] - prefix[lower[0]]
        x1, y1 = lower
        x2, y2 = upper
        return prefix[x2][y2] - prefix[x1][y2] - prefix[x2][y1] + prefix[x1][y1]

    def query_count(self, lower, upper):
        if len(lower) != self.dimensions or len(upper) != self.dimensions or any(
                type(a) is not int or type(b) is not int or not 0 <= a <= b <= self.n
                for a, b in zip(lower, upper)):
            raise ValueError("invalid query bounds")
        if any(a == b for a, b in zip(lower, upper)):
            return 0
        total = 0
        for axis in range(self.dimensions):
            lo = tuple(lower[j] for j in range(self.dimensions) if j != axis)
            hi = tuple(upper[j] for j in range(self.dimensions) if j != axis)
            total += self.count(axis, lower[axis], lo, hi)
            total += self.count(axis, upper[axis], lo, hi)
        return total

    def direct_membership(self, lower, upper):
        bits = [all(a <= value < b for value, a, b in zip(point, lower, upper))
                for point in self.order]
        return sum(a != b for a, b in zip(bits, bits[1:]))


def calculated_face(curve, axis, boundary, lower, upper):
    """Graph cut identity counts edges between the two disjoint half-boxes."""
    if type(axis) is not int or not 0 <= axis < curve.dimensions:
        raise ValueError("invalid normal axis")
    n = 1 << curve.bits[axis]
    if type(boundary) is not int or not 0 <= boundary <= n:
        raise ValueError("invalid normal axis or boundary")
    if len(lower) != curve.dimensions - 1 or len(upper) != curve.dimensions - 1:
        raise ValueError("face must specify all tangential coordinates")
    lo, hi = list(lower), list(upper)
    lo.insert(axis, 0)
    hi.insert(axis, n)
    left_hi, right_lo = hi.copy(), lo.copy()
    left_hi[axis], right_lo[axis] = boundary, boundary
    numerator = curve.count(lo, left_hi) + curve.count(right_lo, hi) - curve.count(lo, hi)
    require(numerator >= 0 and numerator % 2 == 0, "invalid graph-cut identity")
    return numerator // 2


def maximum_face(oracle, axis, extents):
    if len(extents) != oracle.dimensions - 1 or any(
            type(value) is not int or not 1 <= value <= oracle.n for value in extents):
        raise ValueError("invalid face dimensions")
    best, witness, placements = -1, None, 0
    for boundary in range(1, oracle.n):
        for lower in itertools.product(*(range(oracle.n - w + 1) for w in extents)):
            upper = tuple(a + w for a, w in zip(lower, extents))
            count = oracle.count(axis, boundary, lower, upper)
            if count > best:
                best, witness = count, (boundary, lower)
            placements += 1
    return best, witness, placements


def face_study(two_d_bits=6, three_d_bits=3):
    rows, exact_checks, witness_checks = [], 0, 0
    for dimensions, maximum_bits in ((2, two_d_bits), (3, three_d_bits)):
        for bits in range(1, maximum_bits + 1):
            oracle = FaceOracle(bits, dimensions)
            n = oracle.n
            pattern = HilbertAnalyticalPattern2D(bits) if dimensions == 2 else None
            # Exhaustively check every finite face for these small grids.
            if (dimensions == 2 and bits <= 4) or dimensions == 3:
                intervals = [(a, b) for a in range(n) for b in range(a + 1, n + 1)]
                for axis in range(dimensions):
                    for boundary in range(n + 1):
                        for tangents in itertools.product(intervals, repeat=dimensions - 1):
                            lower, upper = tuple(t[0] for t in tangents), tuple(t[1] for t in tangents)
                            expected = oracle.count(axis, boundary, lower, upper)
                            computed = calculated_face(oracle.curve, axis, boundary, lower, upper)
                            require(expected == computed, ("face mismatch", dimensions, bits, axis,
                                                           boundary, lower, upper))
                            if pattern is not None:
                                value = pattern.count_horizontal(
                                    boundary if axis == 1 else n - boundary,
                                    (lower[0], upper[0]), "I" if axis == 1 else "R90")
                                require(value == expected, "2D orientation-pattern mismatch")
                            exact_checks += 1
            for axis in range(dimensions):
                for extents in itertools.product(range(1, n + 1), repeat=dimensions - 1):
                    maximum, (boundary, lower), placements = maximum_face(oracle, axis, extents)
                    upper = tuple(a + w for a, w in zip(lower, extents))
                    computed = calculated_face(oracle.curve, axis, boundary, lower, upper)
                    require(computed == maximum, "maximum witness mismatch")
                    area = prod(extents)
                    require(maximum <= area, "face exceeds available unit edges")
                    if dimensions == 2 and (axis == 1 or extents[0] <= n // 2):
                        require(maximum == area, "2D sharp area-bound identity")
                    rows.append({
                        "dimensions": dimensions, "bits": bits, "axis": axis,
                        "extent_1": extents[0], "extent_2": extents[1] if dimensions == 3 else "",
                        "face_area": area, "maximum_crossings": maximum,
                        "witness_boundary": boundary, "witness_lower": lower,
                        "placements_covered": placements,
                        "saturates_area_bound": maximum == area,
                        "status": "sharp_finite_grid_maximum_not_closed_form_for_all_dimensions",
                    })
                    witness_checks += 1
    return rows, {"all_face_checks": exact_checks, "maximum_witness_checks": witness_checks}


def independent_face_upper(n, shape, maxima):
    total = sum(
        min(2, n - extent) * maxima[axis][tuple(shape[j] for j in range(len(shape)) if j != axis)]
        for axis, extent in enumerate(shape)
    )
    volume = prod(shape)
    # Each selected or unselected vertex has degree at most two.
    degree_cap = 2 * min(volume, n ** len(shape) - volume)
    return min(total, degree_cap)


def query_study(dimensions, bits):
    oracle = FaceOracle(bits, dimensions)
    n = oracle.n
    maxima = [
        {extent: maximum_face(oracle, axis, extent)[0]
         for extent in itertools.product(range(1, n + 1), repeat=dimensions - 1)}
        for axis in range(dimensions)
    ]
    shapes = [(w,) * dimensions for w in range(1, n + 1)]
    shapes += [(1, n)] if dimensions == 2 else [(1, n, n), (n, 1, n), (n, n, 1)]
    rows, total_checks = [], 0
    for shape in shapes:
        theoretical = independent_face_upper(n, shape, maxima)
        geometric = min(
            sum(min(2, n - shape[i]) * prod(shape[j] for j in range(dimensions) if j != i)
                for i in range(dimensions)),
            2 * min(prod(shape), n ** dimensions - prod(shape)),
        )
        truth_max, computed_max, count, witness = -1, -1, 0, None
        for lower in itertools.product(*(range(n - w + 1) for w in shape)):
            upper = tuple(a + w for a, w in zip(lower, shape))
            truth = oracle.query_count(lower, upper)
            computed = oracle.curve.count(lower, upper)
            require(truth == computed <= theoretical <= geometric,
                    ("query comparison violation", dimensions, bits, shape, lower))
            if bits <= 2:
                require(truth == oracle.direct_membership(lower, upper), "face decomposition mismatch")
            if truth > truth_max:
                truth_max, witness = truth, lower
            computed_max = max(computed_max, computed)
            count += 1
        rows.append({
            "dimensions": dimensions, "bits": bits, "shape": shape,
            "width": shape[0], "square_or_cube": len(set(shape)) == 1,
            "positions": count, "ground_truth_worst_crossings": truth_max,
            "calculated_worst_crossings": computed_max,
            "independent_face_upper": theoretical, "geometric_degree_upper": geometric,
            "rankspace_upper": None, "rankspace_status": "not_a_crossing_bound",
            "worst_position": witness,
        })
        total_checks += count
    return rows, total_checks


def access_study():
    """Keep crossing accuracy separate from actual rank-space node accesses."""
    records, fanout, bits, seed = 4096, 16, 12, 20261011
    rng = Random(seed)
    shuffled = list(range(records))
    rng.shuffle(shuffled)
    datasets = [("identity", list(range(records))), ("reverse", list(reversed(range(records)))),
                ("seeded_permutation", shuffled)]
    sizes = (1, 8, 64, 256, 1024, 2048)
    queries = {}
    for size in sizes:
        # Shared query positions across all curves and data distributions.
        positions = {(0, 0), (records - size, records - size)}
        while len(positions) < 32:
            positions.add((rng.randrange(records - size + 1), rng.randrange(records - size + 1)))
        queries[size] = [((x, y), (x + size, y + size)) for x, y in sorted(positions)]
    rows = []
    for curve in ("HC", "ZC"):
        for data_name, ys in datasets:
            points = sorted(
                enumerate(ys),
                key=(lambda point: hilbert_index_2d(bits, *point)) if curve == "HC"
                else (lambda point: morton_key(bits, point)),
            )
            levels = oracle_levels(points, fanout)
            for size, boxes in queries.items():
                theoretical = (shape_tree_envelope(records, fanout, records, size, size, True)
                               if curve == "HC" else None)
                generic = (shape_tree_envelope(records, fanout, records, size, size, False)
                           if curve == "HC" else None)
                for query_id, q in enumerate(boxes):
                    truth = oracle_visits(levels, q)
                    calculated = rankspace_access_bounds(bits, curve, q, records, fanout)["tree_upper"]
                    require(truth <= calculated, "query-specific upper bound violated")
                    if theoretical is not None:
                        require(truth <= theoretical <= generic, "HC theory envelope violated")
                    rows.append({
                        "records": records, "fanout": fanout, "bits": bits,
                        "curve": curve, "data": data_name, "size": size, "query_id": query_id,
                        "x": q[0][0], "y": q[0][1], "ground_truth_node_reads": truth,
                        "calculated_query_upper": calculated,
                        "our_hc_theoretical_upper": theoretical,
                        "our_theory_status": "HC_generic_strip_refinement" if curve == "HC"
                        else "no_ZC_theorem",
                        "rankspace_upper": None,
                        "rankspace_status": "published_query_sensitive_finite_constants_not_established",
                        "reconstructed_generic_hc_upper_not_rankspace_theorem": generic,
                    })
    return rows


def plot_results(output, faces, queries, access):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False})
    colors = ("#276A9C", "#C67520", "#31816A")
    figures = []
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8))
    for ax, dimensions in zip(axes, (2, 3)):
        bits = max(r["bits"] for r in faces if r["dimensions"] == dimensions)
        selected = [r for r in faces if r["dimensions"] == dimensions and r["bits"] == bits
                    and (dimensions == 2 or r["extent_1"] == r["extent_2"])]
        for axis in range(dimensions):
            rows = [r for r in selected if r["axis"] == axis]
            ax.plot([r["extent_1"] for r in rows], [r["maximum_crossings"] for r in rows],
                    label=f"Normal axis {axis + 1}", color=colors[axis],
                    marker=("o", "s", "^")[axis], markersize=3, markevery=max(1, len(rows) // 8),
                    linestyle=("-", "--", "-.")[axis])
        lengths = sorted({r["extent_1"] for r in selected})
        ax.plot(lengths, [w ** (dimensions - 1) for w in lengths],
                color="#777777", linestyle=":", label="Available grid edges")
        ax.set(title=f"{dimensions}D, p={bits}: all face positions",
               xlabel="Edge length" if dimensions == 2 else "Square-face side length",
               ylabel="Maximum membership crossings", ylim=(0, None))
        ax.legend(fontsize=6.5)
    fig.tight_layout()
    figures.append((fig, "axis_face_maxima"))

    fig, axes = plt.subplots(1, 2, figsize=(7, 3.6))
    for ax, dimensions in zip(axes, (2, 3)):
        rows = [r for r in queries if r["dimensions"] == dimensions and r["square_or_cube"]]
        x = [r["width"] for r in rows]
        ax.plot(x, [r["geometric_degree_upper"] for r in rows], ":", color="#777777",
                label="Geometric + degree cap (not rank-space)")
        ax.plot(x, [r["independent_face_upper"] for r in rows], "--", color=colors[1],
                label="3: independent-face bound")
        ax.plot(x, [r["ground_truth_worst_crossings"] for r in rows], "-", color="#222222",
                label="1: decoded-path ground truth")
        ax.plot(x, [r["calculated_worst_crossings"] for r in rows], "x", color=colors[0],
                markersize=4, label="2: calculated (exactly overlaps 1)")
        ax.set(title=f"{dimensions}D, p={rows[0]['bits']}: worst query position",
               xlabel="Query side length (square / cube)", ylabel="Membership crossings",
               ylim=(0, None))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend([handles[i] for i in (2, 3, 1, 0)],
               [labels[i] for i in (2, 3, 1, 0)],
               loc="lower center", bbox_to_anchor=(0.5, 0.08), ncol=2, fontsize=6.8)
    fig.text(0.5, 0.025, "4: rank-space bounds node accesses, not this quantity; no comparable fourth curve.",
             ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.28, 1, 1))
    figures.append((fig, "crossing_comparison"))

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5))
    for ax, (curve, size) in zip(axes.flat, itertools.product(("HC", "ZC"), (1, 64))):
        rows = [r for r in access if r["curve"] == curve and r["size"] == size]
        keys = ("ground_truth_node_reads", "calculated_query_upper", "our_hc_theoretical_upper")
        for i, key in enumerate(keys):
            values = [r[key] for r in rows if r[key] is not None]
            if values:
                mean = statistics.mean(values)
                ax.bar(i, mean, color=("#444444", colors[0], colors[1])[i], width=0.65)
                ax.errorbar(i, mean, yerr=[[mean - min(values)], [max(values) - mean]],
                            color="#111111", capsize=3, linewidth=0.7)
                ax.text(i, mean + 6, f"{mean:.1f}", ha="center", fontsize=7)
            else:
                ax.text(i, 0.28, "N/A\nHC refinement\nnot applicable", ha="center",
                        transform=ax.get_xaxis_transform(), fontsize=7)
        ax.text(3, 0.28, "N/A\nfinite bound\nunresolved", ha="center",
                transform=ax.get_xaxis_transform(), fontsize=7, color="#555555")
        ax.set_xticks(range(4), ("1: actual", "2: computed", "3: theory", "4: rank-space"), fontsize=7)
        ax.set(xlim=(-0.6, 3.6), ylim=(0, 310),
               title=f"{curve}, query {size} x {size}", ylabel="Model node reads")
    fig.text(0.5, 0.035, "M=4096, B=16. Bars: means; whiskers: min-max over 3 rank datasets x 32 positions.",
             ha="center", fontsize=7)
    fig.text(0.5, 0.012, "Computed = existing query-specific bound, not exact I/O. Theory = HC strip envelope only.",
             ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    figures.append((fig, "requested_four_way_access"))
    for fig, name in figures:
        fig.savefig(output / (name + ".pdf"), bbox_inches="tight",
                    metadata={"CreationDate": None, "ModDate": None,
                              "Subject": "Standalone synthetic diagnostic; unavailable series marked N/A"})
        fig.savefig(output / (name + ".png"), dpi=180, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("choose a new or empty output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    faces, checks = face_study()
    two_d, count2 = query_study(2, 5)
    three_d, count3 = query_study(3, 3)
    queries = two_d + three_d
    access = access_study()
    write_csv(args.output / "face_maxima.csv", faces)
    write_csv(args.output / "query_crossings.csv", queries)
    write_csv(args.output / "requested_four_way_access.csv", access)
    plot_results(args.output, faces, queries, access)
    hc = [r for r in access if r["curve"] == "HC"]
    ratios = [r["calculated_query_upper"] / r["ground_truth_node_reads"] for r in hc]
    summary = {
        "status": "diagnostic_complete_requested_strict_order_not_established",
        "contract": {
            "crossings": "1 independent decoded edges; 2 native exact count; 3 independently maximized faces",
            "node_reads": "1 independent packed-MBR traversal; 2 current full-cut bound; 3 HC strip envelope",
            "rankspace": "No numeric fourth series: strongest published bound not instantiated with proved constants",
            "unavailable_is_not_zero": True,
            "structural_theory": "proof of a sum-of-face-maxima upper bound; finite-grid maxima enumerated",
            "node_theory": "previous full-strip HC refinement, not a transfer of the new finite-face bound",
        },
        "face_checks": checks,
        "all_position_query_checks": count2 + count3,
        "access_cases": len(access),
        "native_crossing_error": 0,
        "independent_face_bound_strictly_above_actual_max": sum(
            r["independent_face_upper"] > r["ground_truth_worst_crossings"] for r in queries),
        "query_families": len(queries),
        "face_bound_improves_geometric_cap": sum(
            r["independent_face_upper"] < r["geometric_degree_upper"] for r in queries),
        "hc_computed_access_bound_ratio_median": statistics.median(ratios),
        "hc_computed_access_bound_ratio_maximum": max(ratios),
        "hc_computed_bound_exceeds_theory_cases": sum(
            r["calculated_query_upper"] > r["our_hc_theoretical_upper"] for r in hc),
        "hc_computed_bound_within_10_percent_of_actual": sum(r <= 1.1 for r in ratios),
        "hc_access_cases": len(hc),
        "rollout": "NO: independent faces are often saturated; no verified rank-space dominance",
        "native_backend": backend_info(),
        "source_sha256": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in ("tools/hilbert_face_bounds_poc.py", "tools/rankspace_worstcase_poc.py",
                         "tools/hilbert_cost_2d_reference.py", "tools/sfc_cost_2d.py",
                         "sfc_crossings_lib/src/sfc_crossings/_reference.py",
                         "tests/test_hilbert_face_bounds_poc.py")
        },
        "result_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in args.output.iterdir() if p.is_file()},
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
