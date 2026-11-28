"""Measured lambda_t of Equation eq:rsr_lemma1 for the packed trees of Section 6.2.

RSR in Section 6.2 is Equation eq:rsr_lemma1 without a cap,
1 + sum_t (ceil(k/kappa_t) + 4 lambda_t), where lambda_t is the most level-t node MBRs that
one grid line x=b or y=b (0<b<N) meets; a line meets an MBR when the node has records on
both sides of it (x_lo < b <= x_hi in cells), as rankspace_line_levels in
paper/generate_demos.py, which draws the dotted line of Figure fig:rankspace_bounds.

For every run TAG under artifacts/eval-rankspace with a summary.json, this rebuilds the tree
of each dataset, curve, and fanout from the cached sample (PackedTree of
tools.eval_rankspace_bounds), checks it against the saved tree statistics, and writes
lambda_t per level to TAG/rsr_lines.json, which tools.plot_eval_rankspace reads.
At 62.2M records, a dataset takes a few minutes and about 8 GB.

  sfc_crossings_lib/.venv/bin/python -m tools.eval_rsr_lines selfcheck
  sfc_crossings_lib/.venv/bin/python -m tools.eval_rsr_lines run --tags n10m tiger_full
"""

import argparse
import json
import math
import time
from datetime import datetime, timezone

import numpy as np

from tools.eval_rankspace_bounds import OUT, PackedTree, RankSpace, load_points
from tools.rankspace_worstcase_poc import require

FIGURE_VALUES = OUT.parents[1] / "paper" / "figs" / "revision_figure_values.json"
DEFINITION = ("lambda_t = the most level-t MBRs of the tree that one grid line x=b or y=b "
              "(0<b<N) meets, i.e. lo<b<=hi in cells; RSR = 1+sum_t(ceil(k/kappa_t)+4 lambda_t)")


def line_max(lo, hi, n):
    """The most intervals [lo, hi] (cells) with lo < b <= hi over 0 < b < n, and the first such b.
    Lines at b >= n meet nothing, as every coordinate is below n."""
    lo, hi = np.asarray(lo, dtype=np.int64), np.asarray(hi, dtype=np.int64)
    delta = np.bincount(lo + 1, minlength=n + 1) - np.bincount(hi + 1, minlength=n + 1)
    met = np.cumsum(delta)[1:n]
    if not met.size:
        return 0, None
    b = int(np.argmax(met))
    return int(met[b]), b + 1


def tree_lines(tree):
    """Per non-root level, leaves first: nodes, capacity, and the most MBRs a vertical and a
    horizontal line meets (with the first line attaining it), and lambda_t, their maximum."""
    levels = []
    for t, level in enumerate(tree.levels, start=1):
        vertical, x_at = line_max(level["minx"], level["maxx"], tree.n)
        horizontal, y_at = line_max(level["miny"], level["maxy"], tree.n)
        levels.append({"t": t, "capacity": int(level["capacity"]), "nodes": int(len(level["minx"])),
                       "vertical": vertical, "x_at": x_at, "horizontal": horizontal, "y_at": y_at,
                       "line_nodes": max(vertical, horizontal)})
    return levels


def check_stats(tree, saved, label):
    """The rebuilt tree has the saved height, node counts, and leaf-box sums."""
    stats = tree.stats()
    require(stats["height"] == saved["height"] and stats["nodes"] == saved["nodes"],
            f"{label}: height or node count differs from summary.json")
    for new, old in zip(stats["levels"], saved["levels"]):
        require(new["nodes"] == old["nodes"] and new["capacity"] == old["capacity"],
                f"{label}: level {new['t']} differs from summary.json")
        for key in ("area_sum", "perimeter_sum"):
            require(math.isclose(new[key], old[key], rel_tol=1e-12),
                    f"{label}: level {new['t']} {key} {new[key]} != {old[key]}")


def run(tags):
    for tag in tags:
        out_dir = OUT / tag
        summary = json.loads((out_dir / "summary.json").read_text())
        n = int(summary["n"])
        result = {"definition": DEFINITION, "n": n, "trees": {}}
        for name, entry in summary["datasets"].items():
            start = time.time()
            x, y, _ = load_points(name, n)
            space = RankSpace(x, y)
            del x, y
            require(space.bits == entry["bits"], f"{tag}/{name}: bits differ from summary.json")
            result["trees"][name] = {}
            for curve in summary["curves"]:
                for fanout in summary["fanouts"]:
                    label = f"{curve}_B{fanout}"
                    tree = PackedTree(space, curve, fanout)
                    check_stats(tree, entry["trees"][label], f"{tag}/{name}/{label}")
                    result["trees"][name][label] = tree_lines(tree)
                    del tree
            del space
            leaf = result["trees"][name]["HC_B102"][0] if "HC_B102" in result["trees"][name] else None
            print(f"{tag}/{name}: {time.time() - start:.0f} s"
                  + (f", HC B=102 leaves per line {leaf['vertical']}/{leaf['horizontal']}" if leaf else ""),
                  flush=True)
            result["created_utc"] = datetime.now(timezone.utc).isoformat()
            (out_dir / "rsr_lines.json").write_text(json.dumps(result, indent=1) + "\n")
        print(f"wrote {out_dir / 'rsr_lines.json'}", flush=True)


def brute_lines(px, py, n, capacity):
    """lambda per axis from the point lists of each node, line by line (reference)."""
    out = []
    for axis in (px, py):
        lo = [int(axis[i:i + capacity].min()) for i in range(0, n, capacity)]
        hi = [int(axis[i:i + capacity].max()) for i in range(0, n, capacity)]
        out.append(max((sum(a < b <= c for a, c in zip(lo, hi)) for b in range(1, n)), default=0))
    return out


def selfcheck(seed=20261025):
    """Equal to the figure's lambda_t (n=N=128, B=10) and to a line-by-line count elsewhere."""
    values = json.loads(FIGURE_VALUES.read_text())["rankspace_bounds"]
    points = np.array(values["points"], dtype=np.int64)
    space = RankSpace(points[:, 0], points[:, 1])
    require(np.array_equal(space.rx, points[:, 0]) and np.array_equal(space.ry, points[:, 1]),
            "the figure's points are not a rank-space permutation")
    for curve, result in values["results"].items():
        got = tree_lines(PackedTree(space, curve, values["fanout"]))
        expected = result["line_levels"]
        require([(g["nodes"], g["capacity"], g["vertical"], g["horizontal"], g["line_nodes"]) for g in got]
                == [(e["nodes"], e["capacity"], e["vertical"], e["horizontal"], e["line_nodes"])
                    for e in expected], f"figure {curve}: {got} != {expected}")
    rng = np.random.default_rng(seed)
    checked = 0
    for n in (37, 200, 1000):
        for curve in ("HC", "ZC"):
            for fanout in (2, 4, 16):
                if fanout >= n:
                    continue
                x, y = rng.permutation(n), rng.permutation(n)
                tree = PackedTree(RankSpace(x, y), curve, fanout)
                for level in tree_lines(tree):
                    cap = level["capacity"]
                    expected = brute_lines(tree.px.astype(np.int64), tree.py.astype(np.int64), n, cap)
                    require([level["vertical"], level["horizontal"]] == expected,
                            f"n={n} {curve} B={fanout} t={level['t']}: {level} != {expected}")
                    checked += 1
    print(f"selfcheck: figure lambda_t of both curves and {checked} levels line by line agree")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selfcheck")
    runner = sub.add_parser("run")
    runner.add_argument("--tags", nargs="+", required=True)
    args = parser.parse_args()
    if args.cmd == "selfcheck":
        selfcheck()
    else:
        run(args.tags)


if __name__ == "__main__":
    main()
