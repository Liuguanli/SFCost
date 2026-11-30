"""Time exact local costs against run enumeration.

Paper Section 6.2.2 (Figure fig:eval_cost_speed). Both methods run on one
thread in C, with one call per batch of queries. Ours counts crossings X with
the sfc_crossings automaton and returns C_L = (X + first + last) / 2. The
traditional method enumerates the runs by range decomposition of the grid's
2^d-ary tree in curve order (tools/csrc/run_enum.c), with curve tables read
from the sfc_crossings decoder. Both must give the same C_L for every query;
in 2D both must also equal analytical_local_cost.

Panel (a) varies the precision p of the saved 2D OSM queries (B = 102). To
reach 32 bits, every face of a saved 24-bit box moves inward by less than half
a 24-bit cell, so rounding outward to p <= 24 returns the saved box. Above 24
bits, both methods time every 64th query in order of C_L at 32 bits; this
sample is also timed at p <= 24 for comparison with all queries. Panel (b)
varies the dimension d at p = 16 on random cubes of side 2^8; outside the
timed region, it records the tile states per query of the general HC counter,
which runs for d >= 3 (2D HC counts its four sides). Each timed
repetition repeats a short batch until it takes 0.1 s, as timeit does; the
reported time is the median over repetitions of the mean time per query.
`run` writes {bits,dims}.csv and .json and copies the sources it ran to
sources/; `plot` draws the figure from the CSVs.

    sfc_crossings_lib/.venv/bin/python -m tools.eval_cost_speed run
    sfc_crossings_lib/.venv/bin/python -m tools.eval_cost_speed plot --paper
"""

import argparse
import csv
import ctypes
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from sfc_crossings import CountingStats, Curve, backend_info
from sfc_crossings._reference import decode

from tools.eval_rankspace_bounds import CURVES, DEFAULT, OUT, ROOT
from tools.eval_rankspace_overhead import coarsen
from tools.paper_fonts import BODY_PT, NOTE_PT, PLOT_SIZES, rc as paper_rc
from tools.rankspace_worstcase_poc import require, write_csv
from tools.sfc_cost_2d import analytical_local_cost

SOURCE = ROOT / "tools" / "csrc" / "run_enum.c"
CFLAGS = ("-O3", "-std=c11", "-Wall", "-Wextra", "-Wpedantic", "-shared", "-fPIC")
PANELS = ("bits", "dims")
BITS = (8, 12, 16, 20, 24, 28, 32)
STRIDE = 64
DIMS = (2, 3, 4)
DIM_BITS, CUBE_BITS, CUBES = 16, 8, 100
SEED = 20261018
WARMUP = 8  # untimed queries per method before each level
MIN_NS = 100_000_000  # a timed repetition repeats a short batch until it takes this long (as timeit)
PROBE_BITS, PROBE_KEYS = 12, 4096
# The Hilbert and Z-order styles of the Parquet and engine figures.
COLORS = {"HC": "#2ca02c", "ZC": "#ff7f0e"}
MARKERS = {"HC": "D", "ZC": "^"}
METHODS = (("ours", "ours", "-"), ("enumeration", "run enumeration", "--"))
FIGURE = "eval_cost_speed"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_curve(kind, bits, dims):
    return Curve.hilbert(bits, dims) if kind == "HC" else Curve.z_order((bits,) * dims)


def child_order(curve, prefix, level):
    """Orthants of a node's children in key order; bit a is set for the upper half of axis a."""
    d = curve.dimensions
    first, step = prefix << (d * level), 1 << (d * (level - 1))
    return tuple(sum(((c >> (level - 1)) & 1) << a for a, c in enumerate(decode(curve, first + q * step)))
                 for q in range(1 << d))


@lru_cache(maxsize=None)
def curve_tables(kind, dims):
    """Read the node states of a curve from the sfc_crossings decoder.

    Nodes with the same child order share a state. A breadth-first search from
    the root finds every state; random keys then check that the tables
    reproduce the decoder."""
    curve, index, orders, queue = make_curve(kind, PROBE_BITS, dims), {}, [], []

    def state(prefix, level):
        order = child_order(curve, prefix, level)
        if order not in index:
            index[order] = len(orders)
            orders.append(order)
            queue.append((prefix, level))
        return index[order]

    state(0, PROBE_BITS)
    nexts = []
    for prefix, level in queue:  # the queue grows while it is read
        require(level > 1, "the probe is too shallow for this curve")
        nexts.append([state(prefix << dims | q, level - 1) for q in range(1 << dims)])
    rng = random.Random(SEED)
    for _ in range(PROBE_KEYS):
        key, cell, s = rng.getrandbits(dims * PROBE_BITS), [0] * dims, 0
        for level in range(PROBE_BITS - 1, -1, -1):
            q = (key >> (dims * level)) & ((1 << dims) - 1)
            for a in range(dims):
                cell[a] |= ((orders[s][q] >> a) & 1) << level
            s = nexts[s][q]
        require(tuple(cell) == decode(curve, key), f"{kind} tables disagree with the decoder")
    tables = (np.asarray(orders, dtype=np.uint8), np.asarray(nexts, dtype=np.uint16))
    for table in tables:
        table.setflags(write=False)
    return tables


def setup(kind, bits, dims):
    """The curve handle, its tables and its first and last cells, built outside the timed region."""
    curve, tables = make_curve(kind, bits, dims), curve_tables(kind, dims)
    if bits:
        require(child_order(curve, 0, bits) == tuple(tables[0][0].tolist()), "the root state depends on p")
    ends = np.asarray([decode(curve, 0), decode(curve, (1 << sum(curve.bits)) - 1)], dtype=np.int64)
    return curve, tables, ends


def _default_compiler():
    if os.environ.get("CC"):
        return os.environ["CC"]
    for cand in (("gcc", "clang", "cc") if sys.platform == "win32" else ("cc", "gcc", "clang")):
        found = shutil.which(cand)
        if found:
            return found
    return "cc"


def build(directory):
    compiler = _default_compiler()
    is_win = sys.platform == "win32"
    flags = [f for f in CFLAGS if not (is_win and f == "-fPIC")]
    if is_win and "gcc" in Path(compiler).name.lower():
        flags.append("-static-libgcc")
    library = Path(directory) / ("run_enum.dll" if is_win else "librun_enum.so")
    subprocess.run([compiler, *flags, "-o", str(library), str(SOURCE)], check=True)
    version = subprocess.run([compiler, "--version"], capture_output=True,
                             text=True, check=True).stdout.splitlines()[0]
    cdll = ctypes.CDLL(str(library))
    count = cdll.run_enum_count
    count.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p,
                      ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    count.restype = ctypes.c_int
    count._cdll = cdll
    return count, {"compiler": compiler, "version": version, "flags": flags}


def queries_of(boxes):
    d = boxes.shape[1] // 2
    return [(tuple(r[:d]), tuple(r[d:])) for r in boxes.tolist()]


def ours(curve, ends, queries, boxes):
    """C_L from the crossings X: a run has two ends, except at the curve's first and last cell."""
    d = curve.dimensions
    start = perf_counter_ns()
    crossings = np.asarray(curve.count_many(queries), dtype=np.int64)
    inside = sum(np.all((boxes[:, :d] <= end) & (end < boxes[:, d:]), axis=1) for end in ends)
    runs = (crossings + inside) >> 1
    return runs, perf_counter_ns() - start


def enumerate_runs(count, tables, bits, boxes):
    orthant, following = tables
    require(boxes.dtype == np.int64 and boxes.ndim == 2 and boxes.flags.c_contiguous
            and orthant.shape[1] == 1 << (boxes.shape[1] // 2), "boxes do not match the tables")
    runs = np.empty(len(boxes), dtype=np.uint64)
    start = perf_counter_ns()
    status = count(boxes.shape[1] // 2, bits, len(orthant), orthant.ctypes.data, following.ctypes.data,
                   boxes.ctypes.data, len(boxes), runs.ctypes.data)
    elapsed = perf_counter_ns() - start
    require(status == 0, "run enumeration rejected a query")
    return runs.astype(np.int64), elapsed


def repeated(call, loops):
    """C_L of the last call and the time of `loops` calls of one batch."""
    total = 0
    for _ in range(loops):
        runs, elapsed = call()
        total += elapsed
    return runs, total


def tile_states(kind, curve, queries):
    """Mean tile states, summed over levels, of the general HC counter; None where another counter runs."""
    if kind != "HC" or curve.dimensions < 3:
        return None
    counted = []
    for lower, upper in queries:
        stats = CountingStats()
        curve.count(lower, upper, stats=stats)
        counted.append(stats.states)
    return float(np.mean(counted))


def time_level(count, kind, bits, boxes, repeats, sample="all"):
    dims = boxes.shape[1] // 2
    curve, tables, ends = setup(kind, bits, dims)
    queries = queries_of(boxes)
    expected = (np.asarray([analytical_local_cost(bits, kind, q) for q in queries], dtype=np.int64)
                if dims == 2 else None)
    head = np.ascontiguousarray(boxes[:WARMUP])
    methods = {
        "ours": (lambda: ours(curve, ends, queries, boxes), lambda: ours(curve, ends, queries[:WARMUP], head)),
        "enumeration": (lambda: enumerate_runs(count, tables, bits, boxes),
                        lambda: enumerate_runs(count, tables, bits, head)),
    }
    loops = {}
    for name, (call, warm) in methods.items():
        runs, elapsed = warm()
        require(expected is None or np.array_equal(runs, expected[:WARMUP]), f"{name} warm-up C_L differs")
        loops[name] = 1
        if elapsed * len(boxes) < MIN_NS * len(head):
            while repeated(call, loops[name])[1] < MIN_NS:
                loops[name] *= 2
    samples = {name: [] for name in methods}
    for _ in range(repeats):
        for name, (call, _) in methods.items():
            runs, elapsed = repeated(call, loops[name])
            if expected is None:
                expected = runs
            require(np.array_equal(runs, expected), f"{name} C_L differs at {kind} d={dims} p={bits}")
            samples[name].append(elapsed / loops[name] / len(boxes) / 1000)
    ours_us = float(np.median(samples["ours"]))
    enum_us = float(np.median(samples["enumeration"]))
    return {
        "curve": kind, "dims": dims, "bits": bits, "sample": sample, "queries": len(boxes),
        "mean_runs": float(expected.mean()), "max_runs": int(expected.max()),
        "ours_us": ours_us, "enumeration_us": enum_us,
        "enumeration_ns_per_run": enum_us * 1000 * len(boxes) / max(int(expected.sum()), 1),
        "speedup": enum_us / ours_us, "ours_loops": loops["ours"], "enumeration_loops": loops["enumeration"],
        "ours_tile_states": tile_states(kind, curve, queries),
        "ours_samples_us": " ".join(f"{v:.4f}" for v in samples["ours"]),
        "enumeration_samples_us": " ".join(f"{v:.4f}" for v in samples["enumeration"]),
    }


def refine(rects, source_bits, bits, rng):
    """Move every face inward by less than half a source cell at a finer precision.

    Rounding outward to the source precision returns the boxes; empty sides stay empty."""
    shift = bits - source_bits
    require(shift >= 1, "refinement needs a finer precision")
    d = rects.shape[1] // 2
    nonempty = (rects[:, d:] > rects[:, :d]).astype(np.int64)
    offsets = rng.integers(0, 1 << (shift - 1), size=rects.shape) * np.hstack([nonempty, -nonempty])
    return np.ascontiguousarray((rects << shift) + offsets)


def report(level):
    print(json.dumps({k: level[k] for k in ("curve", "dims", "bits", "sample", "queries", "mean_runs",
                                            "ours_us", "enumeration_us", "speedup")}), flush=True)


def bits_panel(count, run_dir, repeats, dataset="osm"):
    summary_path, query_path = run_dir / "summary.json", run_dir / f"queries_{dataset}.csv"
    saved = json.loads(summary_path.read_text())
    require(saved["n"] == 10_000_000, f"this experiment uses {dataset} at 10M only")
    source, finest = saved["datasets"][dataset]["bits"], max(BITS)
    with query_path.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if int(r["B"]) == DEFAULT["B"]]
    levels, unsampled = [], {}
    for index, kind in enumerate(CURVES):
        rects = np.asarray([[int(r[k]) for k in ("x1", "y1", "x2", "y2")]
                            for r in rows if r["curve"] == kind], dtype=np.int64)
        fine = refine(rects, source, finest, np.random.default_rng([SEED, index]))
        costs = [analytical_local_cost(finest, kind, q) for q in queries_of(fine)]
        sample = np.sort(np.argsort(costs, kind="stable")[STRIDE // 2::STRIDE])
        for bits in BITS:
            boxes = coarsen(fine, finest, bits)
            sets = [(f"1/{STRIDE}", boxes[sample])]
            if bits <= source:
                require(np.array_equal(boxes, coarsen(rects, source, bits)), "refinement moved a saved box")
                sets.insert(0, ("all", boxes))
            else:
                exact = costs if bits == finest else [analytical_local_cost(bits, kind, q) for q in queries_of(boxes)]
                unsampled[f"{kind} p={bits}"] = float(np.mean(exact))
            for name, chosen in sets:
                levels.append(time_level(count, kind, bits, np.ascontiguousarray(chosen), repeats, name))
                report(levels[-1])
    protocol = {
        "dataset": dataset, "records": saved["n"], "source_bits": source, "fanout": DEFAULT["B"],
        "queries": f"the saved {dataset.upper()} queries at B=102; outward rounding from 32 bits",
        "refinement": f"faces moved inward by U{{0..{(1 << (finest - source - 1)) - 1}}} cells of "
                      f"{finest} bits, numpy default_rng([{SEED}, curve index])",
        "sample": f"every {STRIDE}th query in order of C_L at {finest} bits, from position {STRIDE // 2}; "
                  f"all queries are also timed at p <= {source}",
        "mean_runs_of_all_queries_where_only_the_sample_is_timed": unsampled,
        "inputs": [str(summary_path), str(query_path)],
    }
    return levels, protocol


def dims_panel(count, repeats):
    side, levels = 1 << CUBE_BITS, []
    for d in DIMS:
        lower = np.random.default_rng([SEED, d]).integers(0, (1 << DIM_BITS) - side + 1, size=(CUBES, d))
        boxes = np.ascontiguousarray(np.hstack([lower, lower + side]), dtype=np.int64)
        for kind in CURVES:
            levels.append(time_level(count, kind, DIM_BITS, boxes, repeats))
            report(levels[-1])
    protocol = {
        "queries": f"{CUBES} cubes of side 2^{CUBE_BITS} per dimension at uniform random positions "
                   f"in the 2^{DIM_BITS} grid, numpy default_rng([{SEED}, d]); the same cubes for both curves",
    }
    return levels, protocol


def run(run_dir, output, repeats, panels, dataset="osm"):
    require(repeats >= 1, "repeats must be positive")
    sources = [SOURCE, Path(__file__).resolve()]
    inputs = list(sources)
    if "bits" in panels:
        inputs += [run_dir / "summary.json", run_dir / f"queries_{dataset}.csv"]
    base = {
        "repeats": repeats, "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version, "platform": platform.platform(),
        "numpy": np.__version__, "backend": backend_info(),
        "timing_scope": {
            "ours": "Curve.count_many over the batch plus the endpoint correction to C_L; "
                    "includes argument conversion, excludes building the query list",
            "enumeration": "one ctypes call over the batch; range decomposition of the 2^d-ary tree "
                           "counting runs, with curve tables read from the sfc_crossings decoder",
            "statistic": "median over repetitions of the mean time per query; methods alternate after "
                         f"one untimed warm-up call per method on the first {WARMUP} queries; a repetition "
                         f"repeats a batch shorter than {MIN_NS / 1e9:g} s until its calls take that long "
                         "(loops per level in *_loops)",
            "tile_states": "outside the timed region: CountingStats.states per query (tile states summed "
                           "over levels) of the general HC counter, which runs for d >= 3",
            "excluded": "imports, compilation, curve handles and tables, rank mapping, storage I/O",
        },
        "fingerprints": {str(p): sha256(p) for p in inputs}, "source_snapshots": {},
    }
    output.mkdir(parents=True, exist_ok=True)
    for path in sources:  # later edits, e.g. to the plot, then leave the code that ran on record
        snapshot = Path("sources") / path.relative_to(ROOT)
        (output / snapshot).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, output / snapshot)
        base["source_snapshots"][str(path)] = str(snapshot)
    td_kw = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}
    with tempfile.TemporaryDirectory(prefix="sfc_run_enum_", **td_kw) as directory:
        count, base["baseline_build"] = build(directory)
        for panel in panels:
            load = os.getloadavg() if hasattr(os, "getloadavg") else None
            levels, protocol = (bits_panel(count, run_dir, repeats, dataset=dataset)
                                if panel == "bits" else dims_panel(count, repeats))
            protocol["load_average_1_5_15min"] = {"start": load, "end": os.getloadavg() if hasattr(os, "getloadavg") else None}
            for path, digest in base["fingerprints"].items():
                require(sha256(path) == digest, f"input or source changed during the run: {path}")
            states = {f"{k} d={d}": len(curve_tables(k, d)[0]) for k in CURVES
                      for d in sorted({int(r["dims"]) for r in levels})}
            write_csv(output / f"{panel}.csv", levels)
            (output / f"{panel}.json").write_text(json.dumps(
                {**base, **protocol, "curve_states": states, "levels": levels}, indent=2) + "\n")
            print(f"Wrote {output / panel}.csv and .json", flush=True)


def times(value):
    rounded = float(f"{value:.2g}")
    if rounded >= 1e6:
        return f"{rounded / 1e6:g}M×"
    return f"{rounded / 1e3:g}k×" if rounded >= 1e3 else f"{rounded:g}×"


def shown(rows):
    """Every query where all were timed, otherwise the sample."""
    full = {(r["curve"], r["bits"]) for r in rows if r["sample"] == "all"}
    return [r for r in rows if r["sample"] == "all" or (r["curve"], r["bits"]) not in full]


def draw(ax, rows, key, style, lower=(2, -2, "left", "top")):
    lowest, highest = np.inf, 0.0
    for method, _, _ in METHODS:
        for curve in CURVES:
            level = sorted((r for r in rows if r["curve"] == curve), key=lambda r: int(r[key]))
            median = np.array([float(r[f"{method}_us"]) for r in level])
            samples = [np.array(r[f"{method}_samples_us"].split(), dtype=float) for r in level]
            low, high = np.array([s.min() for s in samples]), np.array([s.max() for s in samples])
            lowest, highest = min(lowest, low.min()), max(highest, high.max())
            ax.errorbar([int(r[key]) for r in level], median,
                        yerr=np.clip([median - low, high - median], 0, None),
                        elinewidth=0.5, capsize=1.2, capthick=0.5, **style[method, curve])
    # Label every point at which ours is faster. The times rise along x, so the space above-left of
    # the higher enumeration point and below-right (or right) of the lower one stays clear of the lines.
    for x in sorted({int(r[key]) for r in rows}):
        at = sorted((r for r in rows if int(r[key]) == x), key=lambda r: -float(r["enumeration_us"]))
        for r, (dx, dy, ha, va) in zip(at, ((-2, 2, "right", "bottom"), lower)):
            if float(r["speedup"]) >= 1:
                ax.annotate(times(float(r["speedup"])), (x, float(r["enumeration_us"])),
                            xytext=(dx, dy), textcoords="offset points", ha=ha, va=va, fontsize=NOTE_PT,
                            fontweight="bold", color=COLORS[r["curve"]])
    ticks = sorted({int(r[key]) for r in rows})
    sampled = {int(r[key]) for r in rows if r["sample"] != "all"}
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t}*" if t in sampled else f"{t}" for t in ticks])
    return lowest, highest


def figure(bits_rows, dims_rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator, NullFormatter

    plt.rcParams.update({**paper_rc(**PLOT_SIZES), "axes.linewidth": 0.5,
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5})
    style = {(m, c): dict(color=COLORS[c], linestyle=ls, linewidth=1.2 if m == "ours" else 0.8,
                          marker=MARKERS[c], markersize=3.2, markeredgewidth=0.7,
                          markerfacecolor=COLORS[c] if m == "ours" else "white")
             for m, _, ls in METHODS for c in CURVES}
    fig, (left, right) = plt.subplots(1, 2, figsize=(3.76, 2.13), sharey=True,
                                      gridspec_kw={"width_ratios": (2.3, 1.3), "wspace": 0.06})
    bounds = [draw(left, shown(bits_rows), "bits", style),
              draw(right, dims_rows, "dims", style, lower=(3, 2, "left", "center"))]
    lowest, highest = min(b[0] for b in bounds), max(b[1] for b in bounds)
    left.set_yscale("log")
    # Label every decade; the automatic count shrinks as the tick labels grow.
    left.yaxis.set_major_locator(LogLocator(numticks=9))
    left.set_ylim(10 ** np.floor(np.log10(lowest)), 10 ** np.ceil(np.log10(highest)))
    left.yaxis.set_minor_formatter(NullFormatter())
    xa, xb = left.get_xticks(), right.get_xticks()
    left.set_xlim(xa[0] - 1.2, xa[-1] + 6.3)
    right.set_xlim(xb[0] - 1.45, xb[-1] + 1.7)
    left.set_xlabel("(a) grid precision $p$", labelpad=1)
    right.set_xlabel("(b) dimensions $d$", labelpad=1)
    for ax, rows, key in ((left, bits_rows, "dims"), (right, dims_rows, "bits")):
        fixed = {int(r[key]) for r in rows}
        require(len(fixed) == 1, f"a panel must hold {key} fixed")
        name = "d" if key == "dims" else "p"
        ax.text(0.04, 0.96, f"${name}={fixed.pop()}$", transform=ax.transAxes, ha="left", va="top",
                fontsize=BODY_PT - 1)
    left.set_ylabel("time per query ($\\mu$s)", labelpad=1)
    for ax in (left, right):
        ax.grid(True, which="major", axis="y", linewidth=0.3, alpha=0.4)
        ax.tick_params(pad=1)
    handles = [Line2D([], [], label=f"{c}, {name}", **style[m, c]) for m, name, _ in METHODS for c in CURVES]
    fig.tight_layout(pad=0.2)
    a, b = left.get_position(), right.get_position()
    fig.legend(handles=handles, ncol=2, loc="lower center", bbox_to_anchor=((a.x0 + b.x1) / 2, a.y1 + 0.005),
               frameon=False, handlelength=2.2, columnspacing=1.2, handletextpad=0.4, borderaxespad=0.0)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", pad_inches=0.01, dpi=200)
    plt.close(fig)


def plot(output, paper):
    panels = {}
    for panel in PANELS:
        with (output / f"{panel}.csv").open(newline="") as handle:
            panels[panel] = list(csv.DictReader(handle))
        require(panels[panel], f"{panel}.csv has no rows")
    figure(panels["bits"], panels["dims"], output / FIGURE)
    print(f"Wrote {output / FIGURE}.pdf and .png", flush=True)
    if paper:
        shutil.copy(output / f"{FIGURE}.pdf", ROOT / "paper" / "figs" / f"{FIGURE}.pdf")
        print(f"Copied to paper/figs/{FIGURE}.pdf", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    timing = sub.add_parser("run", help="time both methods and write the panel CSVs")
    timing.add_argument("--run-dir", type=Path, default=OUT / "n10m")
    timing.add_argument("--output", type=Path, default=OUT / "cost_speed")
    timing.add_argument("--repeats", type=int, default=5)
    timing.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    timing.add_argument("--dataset", default="osm")
    drawing = sub.add_parser("plot", help="draw the figure from the panel CSVs")
    drawing.add_argument("--output", type=Path, default=OUT / "cost_speed")
    drawing.add_argument("--paper", action="store_true", help="also copy the PDF to paper/figs")
    args = parser.parse_args()
    if args.command == "run":
        run(args.run_dir, args.output, args.repeats, args.panels, dataset=args.dataset)
    else:
        plot(args.output, args.paper)


if __name__ == "__main__":
    main()
