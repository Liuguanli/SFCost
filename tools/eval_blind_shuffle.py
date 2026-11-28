"""Blind test of U_pi(Q;H) (Section 6.2.4): move every record inside its histogram cell.

U_pi(Q;H) with a 2^l x 2^l histogram sees the data only through the query, the curve, n, B,
and the cell counts; A needs the built tree. Moving every record to a random position inside
its cell (per axis, a random permutation of the ranks of each cell column or row, so rank space
stays a permutation) keeps the counts of every histogram with at most l bits per side. The
bound must therefore stay bit-identical while the tree and its reads A change, and it must
still hold. The run uses the sweep and strided queries of tools.eval_rankspace_bounds at the
default fanout, two shuffles inside the cells of the default histogram and one inside the cells
of a coarse one (l=6). With --tag, the unshuffled reads and bounds must equal those saved by
that run. At 62.2M records, both curves take about 15 min and 6 GB.

  sfc_crossings_lib/.venv/bin/python -m tools.eval_blind_shuffle selfcheck
  sfc_crossings_lib/.venv/bin/python -m tools.eval_blind_shuffle run --dataset osm \
      --n 62174885 --tag osm_62m
"""

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np

from tools.eval_rankspace_bounds import (
    CURVES, DEFAULT, OUT, SEED, Histogram, PackedTree, RankSpace, _geometry_chunk,
    certificate_levels, default_hist, geometry_for, grid_queries, load_points, sweep_queries)
from tools.rankspace_worstcase_poc import require

COARSE = 6


def shuffled(rx, ry, shift, rng):
    """New ranks: inside every block of 2^shift ranks per axis, a random permutation."""
    out = []
    for ranks in (rx, ry):
        order = np.lexsort((rng.random(len(ranks)), ranks >> shift))
        new = np.empty(len(ranks), np.int64)
        new[order] = np.arange(len(ranks))
        out.append(new)
    return out


def measure(space, rects, geometry, hists, curve, fanout):
    """A, k, U_pi(Q;k), and U_pi(Q;H) per histogram; per-level violations of each bound."""
    tree = PackedTree(space, curve, fanout)
    info = tree.info()
    reads = np.zeros((len(rects), len(info)), np.int64)
    answers = np.zeros(len(rects), np.int64)
    for i, rect in enumerate(rects):
        reads[i], answers[i] = tree.search(rect)
    upper_k = certificate_levels(geometry, rects, answers, space.n, info)
    out = {"A": 1 + reads.sum(1), "k": answers, "U_k": 1 + upper_k.sum(1),
           "viol_k": int(np.sum(reads > upper_k))}
    for h, hist in hists.items():
        upper = certificate_levels(geometry, rects, hist.bound(rects), space.n, info, hist=hist,
                                   curve=curve)
        out[f"U_H{h}"] = 1 + upper.sum(1)
        out[f"viol_H{h}"] = int(np.sum(reads > upper))
    return out


def variants(levels):
    """(name, shuffle level or None, seed): the data, two shuffles inside the finest cells, and
    one inside each coarser histogram's cells."""
    finest = max(levels)
    out = [("orig", None, 0), (f"shuf{finest}a", finest, 1), (f"shuf{finest}b", finest, 2)]
    out += [(f"shuf{h}", h, 3 + i) for i, h in enumerate(sorted(levels)[:-1])]
    return out


def blind(rx, ry, bits, rects, sweeps, curves, fanout, levels, geometry_of, log=print):
    """Per curve, the results of every variant and their comparison with the data; the first
    `sweeps` queries are sweep positions, and geometry_of(curve) gives their geometry."""
    n = len(rx)
    result, arrays = {}, {}
    for curve in curves:
        geometry = geometry_of(curve)
        runs = {}
        for name, level, seed in variants(levels):
            vx, vy = (rx, ry) if level is None else shuffled(
                rx, ry, bits - level, np.random.default_rng([SEED, seed]))
            space = SimpleNamespace(n=n, bits=bits, rx=vx, ry=vy)
            hists = {h: Histogram(space, h) for h in levels}
            if level is not None:
                require(np.array_equal(np.sort(vx), np.arange(n))
                        and np.array_equal(np.sort(vy), np.arange(n)), "shuffle broke rank space")
                for h in levels:
                    if h <= level:
                        base = Histogram(SimpleNamespace(n=n, bits=bits, rx=rx, ry=ry), h)
                        require(np.array_equal(base.counts, hists[h].counts),
                                f"{name}: the l={h} histogram changed")
            runs[name] = measure(space, rects, geometry, hists, curve, fanout)
            runs[name]["moved"] = float(np.mean((vx != rx) | (vy != ry)))
            for key in ("A", "k", "U_k", *[f"U_H{h}" for h in levels]):
                arrays[f"{curve}_{name}_{key}"] = runs[name][key]
            log(f"{curve} {name}: moved {runs[name]['moved']:.3f}, A total "
                f"{int(runs[name]['A'].sum())}, violations "
                + ", ".join(f"{key[5:]} {runs[name][key]}" for key in runs[name]
                            if key.startswith("viol_")))
            del vx, vy, space, hists
        orig = runs["orig"]
        summary = {"orig": {key: orig[key] for key in orig if key.startswith("viol_")}}
        for name, level, _ in variants(levels)[1:]:
            run_ = runs[name]
            change = run_["A"] - orig["A"]
            summary[name] = {
                "moved": run_["moved"],
                **{f"U_H{h}_identical": bool(np.array_equal(orig[f"U_H{h}"], run_[f"U_H{h}"]))
                   for h in levels if h <= level},
                "A_changed": int(np.count_nonzero(change)),
                "A_up": int(np.count_nonzero(change > 0)),
                "A_down": int(np.count_nonzero(change < 0)),
                "max_A_ratio": float(np.max(np.maximum(run_["A"] / orig["A"], orig["A"] / run_["A"]))),
                "sweep_A_changed": int(np.count_nonzero(change[:sweeps])),
                "k_changed": int(np.count_nonzero(run_["k"] != orig["k"])),
                **{key: run_[key] for key in run_ if key.startswith("viol_")},
                **{f"max_A_over_U_H{h}": float(np.max(run_["A"] / run_[f"U_H{h}"])) for h in levels},
            }
        result[curve] = summary
    return result, arrays


def check_saved(tag, name, curve, fanout, h, rects, orig):
    """The unshuffled A, k, U_pi(Q;k), U_pi(Q;H) equal the saved sweep and strided rows."""
    path = OUT / tag / f"queries_{name}.csv"
    keep = {"sweep": {}, "grid": {}}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            if row["curve"] == curve and int(row["B"]) == fanout and row["workload"] in keep:
                keep[row["workload"]][int(row["qid"])] = row
    rows = [keep["sweep"][i] for i in range(len(keep["sweep"]))]
    rows += [keep["grid"][i] for i in range(len(keep["grid"]))]
    require(len(rows) == len(rects), f"{path}: {len(rows)} saved rows, {len(rects)} queries")
    for i, row in enumerate(rows):
        require(tuple(int(row[key]) for key in ("x1", "y1", "x2", "y2")) == tuple(rects[i]),
                f"{path}: query {i} differs")
        for key, column in (("A", "A"), ("k", "k"), ("U_k", "U_k"), (f"U_H{h}", f"U_H_h{h}")):
            require(int(orig[key][i]) == int(row[column]), f"{path}: {curve} query {i} {column} differs")
    return len(rows)


def run(name, n, tag, curves, workers):
    start = time.time()
    x, y, meta = load_points(name, n)
    space = RankSpace(x, y)
    rx, ry, bits = space.rx, space.ry, space.bits
    del x, y, space
    fanout, h = DEFAULT["B"], default_hist(n)
    levels = (COARSE, h)
    sweep, _ = sweep_queries(n, DEFAULT["area"], DEFAULT["aspect"])
    grid, _ = grid_queries(n)
    rects = np.concatenate([sweep, grid])

    def geometry_of(curve):  # the cached geometry of the run's sweep and strided workloads
        parts = [geometry_for(bits, curve, rs, workers) for rs in (sweep, grid)]
        return {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}

    def log(text):
        print(f"{name} {text} ({time.time() - start:.0f} s)", flush=True)

    result, arrays = blind(rx, ry, bits, rects, len(sweep), curves, fanout, levels, geometry_of, log)
    checked = {}
    if tag:
        for curve in curves:
            orig = {key[len(curve) + 6:]: arrays[key] for key in arrays
                    if key.startswith(f"{curve}_orig_")}
            checked[curve] = check_saved(tag, name, curve, fanout, h, rects, orig)
    out_dir = OUT / "blind"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"{name}_{n}"
    np.savez_compressed(f"{stem}.npz", rects=rects, **arrays)
    summary = {"dataset": name, "n": n, "bits": bits, "fanout": fanout, "hists": list(levels),
               "queries": len(rects), "sweep": len(sweep), "strided": len(grid), "meta": meta,
               "matches_saved_run": {"tag": tag, "rows": checked} if tag else None,
               "curves": result, "seconds": time.time() - start,
               "created_utc": datetime.now(timezone.utc).isoformat()}
    with open(f"{stem}.json", "w") as handle:
        json.dump(summary, handle, indent=1, default=str)
    bad = sum(v for c in result.values() for s in c.values() for key, v in s.items()
              if key.startswith("viol_"))
    same = all(v for c in result.values() for s in c.values() for key, v in s.items()
               if key.endswith("_identical"))
    require(bad == 0 and same, f"blind test failed; see {stem}.json")
    print(f"wrote {stem}.json: bounds unchanged by every shuffle, no violation")


def selfcheck(seed=20261026):
    """Small random data: shuffles keep the cell counts and the bounds, and A changes."""
    rng = np.random.default_rng(seed)
    changed = 0
    for n in (1000, 5000):
        space = RankSpace(rng.random(n), rng.random(n) ** 3)
        rects = []
        for _ in range(300):
            x1, y1 = rng.integers(0, n, 2)
            rects.append((x1, y1, rng.integers(x1 + 1, n + 1), rng.integers(y1 + 1, n + 1)))
        rects = np.array(rects, dtype=np.int64)
        geometry = {curve: _geometry_chunk((space.bits, curve, rects)) for curve in CURVES}
        for fanout in (4, 16):
            result, _ = blind(space.rx, space.ry, space.bits, rects, 0, CURVES, fanout, (3, 6),
                              geometry.get, log=lambda text: None)
            for curve, summary in result.items():
                for name, values in summary.items():
                    require(all(v == 0 for key, v in values.items() if key.startswith("viol_")),
                            f"n={n} B={fanout} {curve} {name}: violation {values}")
                    require(all(v for key, v in values.items() if key.endswith("_identical")),
                            f"n={n} B={fanout} {curve} {name}: bound changed {values}")
                    changed += values.get("A_changed", 0)
    require(changed > 0, "no shuffle changed the reads")
    print(f"selfcheck: bounds unchanged and valid under every shuffle; A changed in {changed} searches")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selfcheck")
    runner = sub.add_parser("run")
    runner.add_argument("--dataset", default="osm")
    runner.add_argument("--n", type=int, default=62_174_885)
    runner.add_argument("--tag", help="saved run whose unshuffled rows must match")
    runner.add_argument("--curves", nargs="+", default=list(CURVES))
    runner.add_argument("--workers", type=int)
    args = parser.parse_args()
    if args.cmd == "selfcheck":
        selfcheck()
    else:
        run(args.dataset, args.n, args.tag, args.curves, args.workers)


if __name__ == "__main__":
    main()
