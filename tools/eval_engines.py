#!/usr/bin/env python3
"""Engine experiment of Section 6.4: inputs, runs and figure.

    sfc_crossings_lib/.venv/bin/python -m tools.eval_engines prepare
    sfc_crossings_lib/.venv/bin/python -m tools.eval_engines run [--engines hudi,iceberg,delta]
    sfc_crossings_lib/.venv/bin/python -m tools.eval_engines plot [--paper]

prepare writes, for the 1M-row NYC and TPC-H samples of tools/eval_parquet_layouts.py,
artifacts/eval-engines/data/<dataset>/part-0000{0..3}.parquet (id, u, v; 250,000 rows each,
in sample order) plus queries.csv (the same 400 queries) and dataset.json. TPC-H dates
become epoch days (INT), as in the queries.

run installs the advisor modules and runs the HudiExperiment, IcebergExperiment and
DeltaExperiment classes of sfc_layout_advisor/it (Maven profile it, JDK 17 on JAVA_HOME,
engine sources under frameworks/ not needed); each appends one JSON line per measured layout
or selection to artifacts/eval-engines/results/<engine>.jsonl (replaced unless --append) and
logs to <engine>.log next to it.

plot reads artifacts/eval-engines/results/*.jsonl and writes eval_engines.pdf/.png and
eval_engines_summary.json to artifacts/eval-engines/figs (--paper also copies the PDF to
paper/figs).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "artifacts" / "eval-parquet"
OUT = ROOT / "artifacts" / "eval-engines"
ADVISOR = ROOT / "sfc_layout_advisor"
ENGINES = ("hudi", "iceberg", "delta")
SEED = 20261017  # tools/eval_parquet_layouts.py
ROWS = 1_000_000
PARTS = 4
NAMES = {"nyc": "NYC", "tpch": "TPC-H", "hudi": "Hudi", "iceberg": "Iceberg", "delta": "Delta"}
COLORS = {"INGEST": "#888888", "LINEAR": "#1f77b4", "ZORDER": "#ff7f0e", "HILBERT": "#2ca02c"}
MARKERS = {"INGEST": "o", "LINEAR": "s", "ZORDER": "^", "HILBERT": "D"}
# Rows of the figure: the maintenance methods among which the advisor picks, at T = 1.
FIGURE_ROWS = (
    ("hudi", "hudi.clustering.linear", "linear"),
    ("hudi", "hudi.clustering.zorder", "Z-order"),
    ("hudi", "hudi.clustering.hilbert", "Hilbert"),
    ("iceberg", "iceberg.rewrite.sort.linear", "sort"),
    ("iceberg", "iceberg.rewrite.zorder", "Z-order"),
    ("iceberg", "iceberg.rewrite.hilbert", "Hilbert"),
    ("delta", "delta.optimize.zorder", "Z-order"),
    ("delta", "delta.optimize.zorder.sorted", "+ sorted"),
    ("delta", "delta.liquid.hilbert", "liquid"),
    ("delta", "delta.liquid.hilbert.sorted", "+ sorted"),
)


def rowid_checksum(rowids: np.ndarray) -> str:
    return hashlib.sha256(np.sort(np.asarray(rowids, dtype=np.int64)).astype("<i8").tobytes()).hexdigest()


def days(arr: pa.ChunkedArray) -> np.ndarray:
    return arr.cast(pa.int32()).to_numpy()


def sample(name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, pa.DataType]:
    """Row ids and the two layout columns of the 1M-row sample, in sample (ingest) order."""
    if name == "nyc":
        t = pq.read_table(EVAL / "data" / "nyc_1000000_prepared.parquet", columns=["__rowid", "Start_Lon", "Start_Lat"])
        rowid = t["__rowid"].to_numpy()
        u = t["Start_Lon"].to_numpy()
        v = t["Start_Lat"].to_numpy()
        return rowid, u, v, pa.float64()
    t = pq.read_table(EVAL / "data" / "tpch_6001215_prepared.parquet", columns=["__rowid", "l_shipdate", "l_receiptdate"])
    total = t.num_rows
    if not np.array_equal(t["__rowid"].to_numpy(), np.arange(total)):
        raise AssertionError("tpch_6001215_prepared.parquet is not in source order")
    rng = np.random.default_rng(SEED)
    chosen = np.sort(rng.choice(total, ROWS, replace=False).astype(np.int64))
    t = t.take(pa.array(chosen))
    return chosen, days(t["l_shipdate"]), days(t["l_receiptdate"]), pa.int32()


def prepare(_: argparse.Namespace) -> None:
    for name in ("nyc", "tpch"):
        run = EVAL / f"{name}_{ROWS}"
        spec = json.loads((run / "dataset.json").read_text())
        rowid, u, v, kind = sample(name)
        if len(rowid) != ROWS or rowid_checksum(rowid) != spec["rowid_checksum"]:
            raise AssertionError(f"{name}: sample differs from {run / 'dataset.json'}")
        out = OUT / "data" / name
        out.mkdir(parents=True, exist_ok=True)
        for old in out.glob("part-*.parquet"):
            old.unlink()
        size = ROWS // PARTS
        for k in range(PARTS):
            s = slice(k * size, (k + 1) * size)
            table = pa.table({"id": pa.array(rowid[s], pa.int64()), "u": pa.array(u[s], kind), "v": pa.array(v[s], kind)})
            pq.write_table(table, out / f"part-{k:05d}.parquet", compression="zstd")
        shutil.copyfile(run / "queries.csv", out / "queries.csv")
        meta = {"dataset": name, "rows": ROWS, "parts": PARTS, "rowid_checksum": spec["rowid_checksum"],
                "u": spec["u_col"], "v": spec["v_col"], "type": "double" if kind == pa.float64() else "int",
                "queries": str((run / "queries.csv").relative_to(ROOT))}
        (out / "dataset.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"{name}: {ROWS} rows in {PARTS} parts -> {out.relative_to(ROOT)}")


def argline(heap: str) -> str:
    """The POM's Spark test JVM options with a larger heap."""
    pom = (ADVISOR / "pom.xml").read_text()
    m = re.search(r"<spark.test.argLine>(.*?)</spark.test.argLine>", pom, re.S)
    if m is None:
        raise SystemExit("spark.test.argLine not found in sfc_layout_advisor/pom.xml")
    return re.sub(r"-Xmx\S+", f"-Xmx{heap}", m.group(1).strip())


def run(args: argparse.Namespace) -> None:
    results = OUT / "results"
    results.mkdir(parents=True, exist_ok=True)
    subprocess.run(["mvn", "-q", "-pl", "advisor-core,advisor-spark", "install", "-DskipTests"],
                   cwd=ADVISOR, check=True)
    for engine in args.engines.split(","):
        if engine not in ENGINES:
            raise SystemExit(f"unknown engine {engine}")
        out = results / f"{engine}.jsonl"
        if out.exists() and not args.append:
            out.unlink()
        cmd = ["mvn", "-Pit", "-pl", f"it/{engine}", "test",
               f"-Dtest={engine.capitalize()}Experiment", "-Dsurefire.failIfNoSpecifiedTests=false",
               f"-Dadvisor.experiment.dir={OUT}", f"-Dadvisor.experiment.datasets={args.datasets}",
               f"-Dspark.test.argLine={argline(args.heap)}"]
        start = time.time()
        with (results / f"{engine}.log").open("w") as log:
            code = subprocess.run(cmd, cwd=ADVISOR, stdout=log, stderr=subprocess.STDOUT).returncode
        lines = out.read_text().splitlines() if out.exists() else []
        print(f"{engine}: exit {code}, {len(lines)} records, {time.time() - start:.0f} s "
              f"(log {(results / f'{engine}.log').relative_to(ROOT)})")
        if code != 0:
            raise SystemExit(code)


def curve(method: str) -> str:
    if method == "as_is":
        return "INGEST"
    if "hilbert" in method:
        return "HILBERT"
    if "zorder" in method:
        return "ZORDER"
    return "LINEAR"


def load_results() -> list[dict]:
    recs = []
    for engine in ENGINES:
        path = OUT / "results" / f"{engine}.jsonl"
        if path.exists():
            recs += [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not recs:
        raise SystemExit(f"no results in {(OUT / 'results').relative_to(ROOT)}; run `run` first")
    return recs


def query_splits(dataset: str) -> np.ndarray:
    with (OUT / "data" / dataset / "queries.csv").open() as f:
        return np.array([row["split"] for row in csv.DictReader(f)])


def summarize(recs: list[dict]) -> dict:
    """Per dataset and engine: every measured layout, the advisor's picks and their regret."""
    out: dict = {}
    for dataset in sorted({r["dataset"] for r in recs}):
        split = query_splits(dataset)
        cal, held = split == "calibration", split == "heldout"
        for engine in ENGINES:
            rs = [r for r in recs if r["dataset"] == dataset and r["engine"] == engine]
            if not rs:
                continue
            layouts = {}
            for r in rs:
                if r["kind"] != "layout":
                    continue
                v, a = np.asarray(r["predictedV"], float), np.asarray(r["actualA"], float)
                if len(v) != len(split) or abs(v[cal].sum() - r["score"]) > 1e-9 * max(1.0, r["score"]):
                    raise AssertionError(f"{engine} {dataset} {r['candidate']}: V does not follow queries.csv")
                under = a > v
                if int(under.sum()) != r["violations"]:
                    raise AssertionError(f"{engine} {dataset} {r['candidate']}: violation count differs")
                layouts[f"{r['method']}@T{r['tasks']}"] = {
                    "candidate": r["candidate"], "method": r["method"], "columns": r["columns"], "tasks": r["tasks"],
                    "guarantee": r["guarantee"], "files": r["files"],
                    "predictedUnits": r["predictedUnits"], "actualUnits": r["actualUnits"],
                    "irregularRowGroups": r["irregularRowGroups"], "queries": len(v),
                    "violations": int(under.sum()),
                    "maxUnderPrediction": float(((a[under] - v[under]) / a[under]).max()) if under.any() else 0.0,
                    "maxUnderRGs": int((a - v).max()) if under.any() else 0,
                    "medianOverRGs": float(np.median(v - a)), "exactQueries": int((v == a).sum()),
                    "medianRelError": float(np.median(np.abs(v[a > 0] - a[a > 0]) / a[a > 0])),
                    "sumV_over_sumA": float(v.sum() / a.sum()),
                    "heldoutA": int(a[held].sum()), "heldoutV": int(v[held].sum()),
                    "calibrationScore": r["score"], "adviseMs": r.get("adviseMs"),
                    "applyMs": r.get("applyMs"), "advisePhasesMs": r.get("advisePhasesMs"),
                    "actualA": [int(x) for x in a],
                }
            as_is = layouts.get("as_is@T1")
            selection = {}
            for r in rs:
                if r["kind"] != "selection":
                    continue
                t = r["tasks"]
                methods = sorted({c["method"] for c in r["ranked"] if c["method"] != "as_is"})
                held_a = {m: layouts[f"{m}@T{t}"]["heldoutA"] for m in methods if f"{m}@T{t}" in layouts}
                pick = r["chosenMethod"]
                pick_a = as_is["heldoutA"] if pick == "as_is" else held_a.get(pick)
                best = min(held_a, key=held_a.get) if held_a else None
                selection[str(t)] = {
                    "pick": r["chosen"], "pickMethod": pick, "reason": r["reason"],
                    "pickHeldoutA": pick_a, "best": best, "bestHeldoutA": held_a.get(best),
                    "regret": None if pick_a is None or best is None else pick_a / held_a[best] - 1,
                    "asIsHeldoutA": as_is["heldoutA"] if as_is else None,
                    "reductionVsAsIs": None if pick_a is None or not as_is else 1 - pick_a / as_is["heldoutA"],
                    "notMeasured": [m for m in methods if m not in held_a],
                    "adviseMs": r["adviseMs"], "advisePhasesMs": r.get("advisePhasesMs"),
                }
            validity = {}
            for x in layouts.values():
                g = validity.setdefault(f"T{x['tasks']} {x['guarantee']}", {"layouts": 0, "pairs": 0, "violations": 0})
                g["layouts"] += 1
                g["pairs"] += x["queries"]
                g["violations"] += x["violations"]
            out.setdefault(dataset, {})[engine] = {
                "engineVersion": rs[0]["engineVersion"], "spark": rs[0]["spark"],
                "layouts": layouts, "selection": selection, "validity": validity}
    for dataset, engines in out.items():
        same = {}
        base = engines.get("hudi", {}).get("layouts", {})
        for e, x in engines.items():
            if e != "hudi" and "as_is@T1" in x["layouts"] and "as_is@T1" in base:
                same[f"as_is hudi={e}"] = x["layouts"]["as_is@T1"]["actualA"] == base["as_is@T1"]["actualA"]
        ice = engines.get("iceberg", {}).get("layouts", {})
        for h, i in (("hudi.clustering.linear", "iceberg.rewrite.sort.linear"),
                     ("hudi.bulk_insert.linear", "iceberg.write.ordered.linear"),
                     ("hudi.clustering.zorder", "iceberg.rewrite.zorder")):
            x, y = base.get(f"{h}@T1"), ice.get(f"{i}@T1")
            if x and y and x["columns"] == y["columns"]:
                same[f"{x['candidate']}={y['candidate']} (T=1)"] = x["actualA"] == y["actualA"]
        delta = engines.get("delta", {}).get("layouts", {})
        for m in ("delta.optimize.zorder", "delta.liquid.hilbert"):
            if f"{m}@T1" in delta and "as_is@T1" in delta:
                same[f"{m}=as_is (T=1)"] = delta[f"{m}@T1"]["actualA"] == delta["as_is@T1"]["actualA"]
        engines["identicalRetainedRGs"] = same
    return out


def figure(summary: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator
    from matplotlib.transforms import offset_copy

    from tools.paper_fonts import BODY_PT, NOTE_PT, PLOT_SIZES, rc as paper_rc

    plt.rcParams.update(paper_rc(**PLOT_SIZES))
    datasets = [d for d in ("nyc", "tpch") if d in summary]
    ys, y, prev = [], 1.4, None
    for engine, _, _ in FIGURE_ROWS:
        y += 0.5 if prev is not None and engine != prev else 0.0
        ys.append(y)
        y += 1
        prev = engine
    top = ys[0] - 1.4
    fig, axes = plt.subplots(1, len(datasets), figsize=(3.545, 2.15), sharey=True, squeeze=False)
    for ax, dataset in zip(axes[0], datasets):
        engines = {k: e for k, e in summary[dataset].items() if k in ENGINES}
        as_is = next(e["layouts"]["as_is@T1"] for e in engines.values() if "as_is@T1" in e["layouts"])
        far = 0.5 * as_is["heldoutA"]
        rows = []
        for (engine, method, _), yy in zip(FIGURE_ROWS, ys):
            e = engines.get(engine, {})
            rows.append((yy, method, e.get("layouts", {}).get(f"{method}@T1"),
                         e.get("selection", {}).get("1", {}).get("pickMethod") == method))
        near = [v for _, _, x, _ in rows if x and x["heldoutA"] < far
                for v in (x["heldoutA"], x["heldoutV"]) if v < far]
        span = max(near) - min(near)
        ax.set_xlim(min(near) - 0.22 * span, max(near) + 0.08 * span)
        side = ax.get_yaxis_transform()
        star = offset_copy(ax.transData, fig=fig, x=-6.5, units="points")

        def offscale(yy, text, color):
            ax.plot([0.975], [yy], marker=">", color=color, markersize=3.2, transform=side, clip_on=False)
            ax.text(0.935, yy, text, transform=side, ha="right", va="center", fontsize=NOTE_PT, color=color)

        ax.text(0.03, top, NAMES[dataset], transform=side, ha="left", va="center", fontsize=BODY_PT,
                fontweight="bold")
        offscale(top, f"as-is {as_is['heldoutA'] / 1e6:.2f}M", COLORS["INGEST"])
        for yy, method, x, pick in rows:
            if x is None:
                ax.text(0.5, yy, "not run", transform=side, ha="center", va="center", fontsize=NOTE_PT,
                        color="0.4")
                continue
            color, marker = COLORS[curve(method)], MARKERS[curve(method)]
            a, v = x["heldoutA"], x["heldoutV"]
            if a >= far:
                offscale(yy, f"{a / 1e6:.2f}M ($V$ {v / 1e6:.2f}M)", color)
                continue
            ax.plot([a, v], [yy, yy], color=color, linewidth=0.6, zorder=1)
            ax.plot([v], [yy], marker=marker, markersize=3.6, markerfacecolor="white",
                    markeredgecolor=color, markeredgewidth=0.7, linestyle="none", zorder=2)
            ax.plot([a], [yy], marker=marker, markersize=3.6, color=color, linestyle="none", zorder=3)
            if pick:
                ax.plot([a], [yy], marker="*", markersize=5.5, color="black", linestyle="none", zorder=4,
                        transform=star)
        ax.set_ylim(ys[-1] + 0.7, top - 0.7)
        ax.set_yticks(ys)
        ax.set_yticklabels([label for _, _, label in FIGURE_ROWS])
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        step = np.diff(ax.get_xticks()).min()
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda val, _, d=0 if step % 1000 == 0 else 1: f"{val / 1e3:.{d}f}k"))
        ax.grid(True, axis="x", linewidth=0.3, alpha=0.4)
    fig.supxlabel("RGs retained by the 200 held-out queries", x=0.6, y=0.02)
    left = axes[0][0]
    groups: dict[str, list[float]] = {}
    for (engine, _, _), yy in zip(FIGURE_ROWS, ys):
        groups.setdefault(engine, []).append(yy)
    for engine, g in groups.items():
        left.annotate(NAMES[engine], xy=(-0.5, (g[0] + g[-1]) / 2), xycoords=("axes fraction", "data"),
                      rotation=90, ha="center", va="center", fontsize=BODY_PT, fontweight="bold",
                      annotation_clip=False)
    handles = [Line2D([], [], marker="o", color="0.25", linestyle="none", markersize=3.6, label="measured"),
               Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor="0.25", linestyle="none",
                      markersize=3.6, label="predicted $V$"),
               Line2D([], [], marker="*", color="black", linestyle="none", markersize=5.5, label="library's pick")]
    fig.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.6, 0.97), frameon=False,
               columnspacing=1.0, handlelength=1.0, handletextpad=0.3)
    fig.tight_layout(pad=0.2, w_pad=0.6, rect=(0.05, 0.04, 1, 1))
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", pad_inches=0.01, dpi=200)
    plt.close(fig)


def plot(args: argparse.Namespace) -> None:
    summary = summarize(load_results())
    figs = OUT / "figs"
    figs.mkdir(parents=True, exist_ok=True)
    figure(summary, figs / "eval_engines")
    slim = json.loads(json.dumps(summary))
    for engines in slim.values():
        for e in engines.values():
            for x in e.get("layouts", {}).values() if isinstance(e, dict) else ():
                x.pop("actualA", None)
    (figs / "eval_engines_summary.json").write_text(json.dumps(slim, indent=1) + "\n")
    print(json.dumps(slim, indent=1))
    if args.paper:
        shutil.copy(figs / "eval_engines.pdf", ROOT / "paper" / "figs" / "eval_engines.pdf")
        print("copied to paper/figs/eval_engines.pdf")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare", help="write the experiment inputs").set_defaults(func=prepare)
    r = sub.add_parser("run", help="run the engine experiments with Maven")
    r.add_argument("--engines", default=",".join(ENGINES))
    r.add_argument("--datasets", default="nyc,tpch")
    r.add_argument("--heap", default="8g", help="test JVM heap (default 8g)")
    r.add_argument("--append", action="store_true", help="keep earlier results of the engines")
    r.set_defaults(func=run)
    f = sub.add_parser("plot", help="draw the figure and write the summary")
    f.add_argument("--paper", action="store_true", help="also copy the PDF to paper/figs")
    f.set_defaults(func=plot)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
