"""OSM-only timing and component ablation for Section 6.

Reuse saved n10m query IDs and geometry for the ablation, but never cached
query geometry for timings. Run from the repository root:

  sfc_crossings_lib/.venv/bin/python -m tools.eval_rankspace_overhead
"""

import argparse
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from sfc_crossings import backend_info
from tools.eval_rankspace_bounds import (
    CURVES, DEFAULT, INF, OUT, Histogram, RankSpace, certificate_levels,
    geometry_for, load_points,
)
from tools.rankspace_square_bound_poc import query_geometry, rect_costs
from tools.rankspace_worstcase_poc import require, write_csv
from tools.sfc_cost_2d import analytical_local_cost


def coarsen(rects, source_bits, bits):
    """Round saved query boxes outward while keeping their normalized positions."""
    require(0 <= bits <= source_bits, "precision must not exceed source precision")
    scale = 1 << (source_bits - bits)
    out = np.empty_like(rects)
    out[:, :2] = rects[:, :2] // scale
    out[:, 2:] = -(-rects[:, 2:] // scale)
    return out


def full_cut_levels(geometry, rects, answers, records, info, hist):
    """Full-cut charging with the same per-rounding histogram record bounds."""
    rx = geometry["rx2"] - geometry["rx1"]
    ry = geometry["ry2"] - geometry["ry1"]
    shell = rx + ry - (rects[:, 2:] - rects[:, :2]).sum(1)[:, None]
    k_r = np.minimum(np.minimum(records, np.minimum(rx, ry)),
                     np.asarray(answers)[:, None] + shell)
    k_r = np.minimum(k_r, hist.count(
        geometry["rx1"], geometry["ry1"], geometry["rx2"], geometry["ry2"],
    ))
    levels = [
        np.minimum(nodes, np.where(
            geometry["valid"], -(-k_r // capacity) + geometry["cut"], INF,
        ).min(1))
        for capacity, nodes in info
    ]
    return np.stack(levels, axis=1) if levels else np.zeros((len(rects), 0), dtype=np.int64)


def summarize_bounds(bounds, actual):
    ratio = np.asarray(bounds, dtype=float) / actual
    require(bool(np.all(bounds >= actual)), "ablation bound falls below saved traversal")
    return {
        "queries": len(actual), "mean_slack": float(ratio.mean()),
        "p95_slack": float(np.percentile(ratio, 95)),
        "mean_bound": float(np.mean(bounds)), "violations": 0,
    }


def ablate(rows, geometry, rects, records, info, hist, curve):
    actual = np.asarray([int(r["A"]) for r in rows])
    answers = hist.bound(rects)
    variants = {
        "query_K_only": certificate_levels(geometry, rects, answers, records, info),
        "histogram_full_cuts": full_cut_levels(
            geometry, rects, answers, records, info, hist,
        ),
        "histogram_counts": certificate_levels(
            geometry, rects, answers, records, info, hist=hist,
        ),
        "histogram_counts_and_positions": certificate_levels(
            geometry, rects, answers, records, info, hist=hist, curve=curve,
        ),
    }
    totals = {name: 1 + levels.sum(1) for name, levels in variants.items()}
    for name, column in (
        ("query_K_only", f"U_K_h{hist.h}"),
        ("histogram_counts_and_positions", f"U_H_h{hist.h}"),
    ):
        require(np.array_equal(totals[name], [int(r[column]) for r in rows]),
                f"{name} differs from saved certificate")
    require(bool(np.all(variants["histogram_counts"]
                        <= variants["histogram_full_cuts"])),
            "localized charging increased the full-cut bound")
    require(bool(np.all(variants["histogram_counts"]
                        <= variants["query_K_only"])),
            "per-rounding counts increased the query-K-only bound")
    require(bool(np.all(variants["histogram_counts_and_positions"]
                        <= variants["histogram_counts"])),
            "position caps increased the count-only bound")
    return ({name: summarize_bounds(value, actual) for name, value in totals.items()},
            totals)


def time_costs(rects, source_bits, curve, repeats):
    results = []
    for bits in (8, 12, 16, 20, 24):
        if bits > source_bits:
            continue
        boxes = [(tuple(r[:2]), tuple(r[2:])) for r in
                 coarsen(rects, source_bits, bits).tolist()]
        expected = [analytical_local_cost(bits, curve, q) for q in boxes]
        times = []
        for _ in range(repeats):
            start = perf_counter_ns()
            observed = [analytical_local_cost(bits, curve, q) for q in boxes]
            elapsed = perf_counter_ns() - start
            require(observed == expected, "cost changed between repetitions")
            times.append(elapsed / len(boxes) / 1000)
        results.append({
            "curve": curve, "bits": bits, "queries": len(boxes),
            "batch_mean_us": times, "median_batch_mean_us": float(np.median(times)),
            "mean_runs": float(np.mean(expected)), "max_runs": max(expected),
        })
    return results


def time_certificates(rows, bits, curve, records, info, hist, repeats):
    """Single-query latency, with no geometry reuse across queries or repetitions."""
    timings = []
    for r in rows:
        rect = tuple(int(r[key]) for key in ("x1", "y1", "x2", "y2"))
        rects = np.asarray([rect], dtype=np.int64)
        samples = []
        for _ in range(repeats):
            rect_costs.cache_clear()
            start = perf_counter_ns()
            geometry = query_geometry(bits, curve, [rect])
            answers = hist.bound(rects)
            upper = certificate_levels(
                geometry, rects, answers, records, info, hist=hist, curve=curve,
            )
            elapsed = perf_counter_ns() - start
            total = int(1 + upper.sum())
            require(total == int(r[f"U_H_h{hist.h}"]),
                    "uncached certificate differs from saved certificate")
            samples.append(elapsed / 1e6)
        timings.append({
            "curve": curve, "workload": r["workload"], "qid": r["qid"],
            "median_ms": float(np.median(samples)), "samples_ms": samples,
        })
    medians = [r["median_ms"] for r in timings]
    return {
        "queries": len(rows), "median_ms": float(np.median(medians)),
        "p95_ms": float(np.percentile(medians, 95)),
    }, timings


def run(run_dir, output, repeats):
    require(repeats >= 1, "repeats must be positive")
    summary_path, query_path = run_dir / "summary.json", run_dir / "queries_osm.csv"
    saved = json.loads(summary_path.read_text())
    require("osm" in saved["datasets"], "run does not contain OSM")
    require(saved["n"] == 10_000_000, "this experiment uses OSM at 10M only")
    with query_path.open(newline="") as handle:
        saved_rows = [r for r in csv.DictReader(handle) if int(r["B"]) == DEFAULT["B"]]
    x, y, meta = load_points("osm", saved["n"])
    require(meta == saved["datasets"]["osm"]["meta"], "OSM source metadata changed")
    ranks = RankSpace(x, y)
    del x, y
    hist_start = perf_counter_ns()
    hist = Histogram(ranks, saved["default"]["h"])
    hist_ms = (perf_counter_ns() - hist_start) / 1e6
    result = {
        "dataset": "osm", "records": ranks.n, "bits": ranks.bits,
        "fanout": DEFAULT["B"], "histogram_bits": hist.h, "repeats": repeats,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
        "backend": backend_info(), "histogram_build_ms": hist_ms,
        "source": meta, "source_run": str(run_dir),
        "timing_scope": {
            "cost": "C-backed analytical_local_cost, scalar Python calls, warm curve handles",
            "certificate": "Python query_geometry plus single-query histogram certificate, no cross-query geometry cache",
            "excluded": "imports, rank mapping, histogram/pyramid construction, tree traversal, storage I/O",
            "cost_queries": "all saved OSM queries at B=102, outward-rounded from p=24",
            "certificate_queries": "all 144 default square strided queries at p=24",
            "histogram_build": "one observed build from already ranked records; not repeated",
        },
        "fingerprints": {}, "source_snapshots": {}, "curves": {},
    }
    root = Path(__file__).resolve().parents[1]
    for path in (summary_path, query_path, Path(__file__),
                 root / "tools/eval_rankspace_bounds.py",
                 root / "tools/rankspace_square_bound_poc.py",
                 root / "tools/sfc_cost_2d.py", root / "tools/sfc_mbr_partition_poc.py"):
        content = path.read_bytes()
        result["fingerprints"][str(path)] = hashlib.sha256(content).hexdigest()
        if path.suffix == ".py":
            snapshot = Path("sources") / path.relative_to(root)
            destination = output / snapshot
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)
            result["source_snapshots"][str(path)] = str(snapshot)
    observations, timing_rows = [], []
    for curve in CURVES:
        rows = [r for r in saved_rows if r["curve"] == curve]
        rects = np.asarray([[int(r[key]) for key in ("x1", "y1", "x2", "y2")]
                            for r in rows], dtype=np.int64)
        tree = saved["datasets"]["osm"]["trees"][f"{curve}_B{DEFAULT['B']}"]
        info = [(v["capacity"], v["nodes"]) for v in tree["levels"]]
        geometry = {}
        for workload in dict.fromkeys(r["workload"] for r in rows):
            indices = [i for i, r in enumerate(rows) if r["workload"] == workload]
            part = geometry_for(ranks.bits, curve, rects[indices])
            for name, value in part.items():
                if name not in geometry:
                    geometry[name] = np.empty((len(rows),) + value.shape[1:], dtype=value.dtype)
                geometry[name][indices] = value
        start = perf_counter_ns()
        hist.pyramid(curve)
        pyramid_ms = (perf_counter_ns() - start) / 1e6
        ablation, totals = ablate(rows, geometry, rects, ranks.n, info, hist, curve)
        expected_costs = np.asarray([
            analytical_local_cost(ranks.bits, curve, (tuple(r[:2]), tuple(r[2:])))
            for r in rects.tolist()
        ])
        require(np.array_equal(expected_costs, geometry["cl"][:, 0]),
                "native cost differs from saved query geometry")
        default_rows = [r for r in rows if r["workload"] == "grid"
                        and float(r["area"]) == DEFAULT["area"]
                        and float(r["aspect"]) == DEFAULT["aspect"]]
        require(len(default_rows) == 144, "expected all 144 default strided queries")
        cost_times = time_costs(rects, ranks.bits, curve, repeats)
        certificate_times, detailed_times = time_certificates(
            default_rows, ranks.bits, curve, ranks.n, info, hist, repeats,
        )
        timing_rows.extend(detailed_times)
        result["curves"][curve] = {
            "pyramid_build_ms": pyramid_ms, "ablation": ablation,
            "cost_timings": cost_times, "certificate_timings": certificate_times,
        }
        for i, row in enumerate(rows):
            observations.append({
                "curve": curve, "workload": row["workload"], "qid": row["qid"],
                "A": int(row["A"]),
                **{name: int(value[i]) for name, value in totals.items()},
            })
        print(curve, json.dumps(result["curves"][curve]), flush=True)
    for path, digest in result["fingerprints"].items():
        require(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest,
                f"input or source changed during the experiment: {path}")
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "ablation.csv", observations)
    write_csv(output / "certificate_timings.csv", timing_rows)
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"Wrote {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=OUT / "n10m")
    parser.add_argument("--output", type=Path, default=OUT / "osm_overhead")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    run(args.run_dir, args.output, args.repeats)


if __name__ == "__main__":
    main()
