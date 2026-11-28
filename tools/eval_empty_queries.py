"""Reads of empty one-cell queries on the lower-bound datasets (Table tab:eval_empty, Section 6.2).

Section sec:rankspace_strict states that on some datasets an empty one-cell query reads
Theta(log_B n log n) nodes, whereas the query-sensitive RSR rate is O(log_B n). For even p, n = N = 2^p, and
sigma = (N-1)/3, the datasets are the rank permutations
  HC: (x, (x+sigma) mod N), query cell (sigma, 2 sigma + 1),
  ZC: (x, (sigma-1-x) mod N), query cell (2 sigma, 2 sigma + 1),
each cell empty because the record of its column lies one row below it. This packs each dataset
with fanout B (PackedTree of tools.eval_rankspace_bounds), searches the cell, checks the search
against a full scan of every level for p <= 16 and against the families' lower bounds
(HC 1 + 3(p-6)(p-4)/32, ZC 1 + (p-6)(p-4)/16 nodes), and prints A and A / log_B n, rounded
half up as in the table.
The default p = 8, 12, ..., 24 take about 5 s and 2.8 GB; results go to
artifacts/eval-rankspace/empty_queries.json.

  sfc_crossings_lib/.venv/bin/python -m tools.eval_empty_queries --p 8 12 16 20 24
"""

import argparse
import json
import math
import time

import numpy as np

from tools.eval_rankspace_bounds import OUT, PackedTree, RankSpace


def family(p, curve):
    n = 1 << p
    sigma = (n - 1) // 3
    x = np.arange(n, dtype=np.int64)
    if curve == "HC":
        y, cell = (x + sigma) % n, (sigma, 2 * sigma + 1)
    else:
        y, cell = (sigma - 1 - x) % n, (2 * sigma, 2 * sigma + 1)
    return x, y, (cell[0], cell[1], cell[0] + 1, cell[1] + 1)


def lower_bound(p, curve):
    return 1 + (3 * (p - 6) * (p - 4) / 32 if curve == "HC" else (p - 6) * (p - 4) / 16)


def run(ps, fanout):
    rows = []
    for p in ps:
        if p % 2 or p < 6:
            raise ValueError("p must be even and at least 6")
        for curve in ("HC", "ZC"):
            start = time.time()
            x, y, rect = family(p, curve)
            space = RankSpace(x, y)
            assert np.array_equal(space.rx, x) and np.array_equal(space.ry, y)
            tree = PackedTree(space, curve, fanout)
            reads, k = tree.search(rect)
            assert k == 0 and space.count(rect) == 0
            if p <= 16:
                assert reads == tree.scan(rect)
            total = 1 + sum(reads)
            assert total >= lower_bound(p, curve), (p, curve, total)
            log_n = p / np.log2(fanout)
            rows.append({"p": p, "curve": curve, "n": 1 << p, "B": fanout, "height": tree.height,
                         "reads": total, "per_level": [int(r) for r in reads],
                         "lower": lower_bound(p, curve), "log_B_n": log_n,
                         "reads_over_logBn": round(total / log_n, 4),
                         "seconds": round(time.time() - start, 1)})
            print(json.dumps(rows[-1]), flush=True)
    for curve in ("HC", "ZC"):
        print(curve, " & ".join(f"{r['reads']} ({math.floor(r['reads'] / r['log_B_n'] * 10 + 0.5) / 10:.1f})"
                                for r in rows if r["curve"] == curve))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--p", type=int, nargs="+", default=[8, 12, 16, 20, 24])
    parser.add_argument("--fanout", type=int, default=4)
    parser.add_argument("--out", default=str(OUT / "empty_queries.json"))
    args = parser.parse_args()
    rows = run(args.p, args.fanout)
    with open(args.out, "w") as handle:
        json.dump(rows, handle, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
