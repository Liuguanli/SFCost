#!/usr/bin/env python3
"""Figure and table for Section 6.3 from tools/eval_parquet_layouts.py runs.

    python -m tools.plot_eval_parquet RUN_DIR [RUN_DIR ...] --names NYC TPC-H [--paper]

Writes to --out (default artifacts/eval-parquet/figs):
  eval_pq.pdf/.png      top: retained RGs vs the bound z+U per query (SFC layouts);
                        bottom: mean MB read per query by query area (all layouts)
  table_pq_paper.tex    held-out RGs, pages and GB per layout, plus the layout each
                        selector picks on calibration queries and its held-out regret
--paper copies eval_pq.pdf into paper/figs; the table body is pasted into Section 6 of paper/paper.tex.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator
import numpy as np
import pandas as pd

from tools.paper_fonts import BODY_PT, PLOT_SIZES, rc as paper_rc

ROOT = Path(__file__).resolve().parents[1]
LAYOUTS = ("INGEST", "LINEAR", "ZORDER", "HILBERT")
SFC = ("LINEAR", "ZORDER", "HILBERT")
COLORS = {"INGEST": "#888888", "LINEAR": "#1f77b4", "ZORDER": "#ff7f0e", "HILBERT": "#2ca02c"}
MARKERS = {"INGEST": "o", "LINEAR": "s", "ZORDER": "^", "HILBERT": "D"}
AREAS = ["0.001%", "0.01%", "0.1%", "1%"]
METRICS = (("rgs_retained", "RGs"), ("pages_retained", "pages"), ("duckdb_returned_bytes", "GB"))


def load(run_dir: Path) -> pd.DataFrame:
    return pd.read_csv(run_dir / "per_query.csv")


def figure(runs, out: Path) -> None:
    plt.rcParams.update(paper_rc(**PLOT_SIZES))
    fig, axes = plt.subplots(2, len(runs), figsize=(3.4, 2.75), squeeze=False)
    for col, (name, df) in enumerate(runs):
        ax = axes[0][col]
        top = 1.0
        for layout in SFC:
            g = df[(df.layout == layout) & (df.rgs_retained > 0)]
            x, y = g.rgs_retained.to_numpy(float), g.theorem_rg_exact.to_numpy(float)
            top = max(top, x.max(), y.max())
            ax.scatter(x, y, s=3, alpha=0.35, linewidths=0, color=COLORS[layout], marker=MARKERS[layout])
        ax.plot([1, 1.5 * top], [1, 1.5 * top], color="black", linewidth=0.6)
        ax.set_xscale("log"); ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            # Label every decade; the automatic count shrinks as the tick labels grow.
            axis.set_major_locator(LogLocator(numticks=9))
        ax.set_xlim(0.8, 1.5 * top); ax.set_ylim(0.8, 1.5 * top)
        ax.text(0.95, 0.06, name, transform=ax.transAxes, ha="right", va="bottom", fontsize=BODY_PT,
                fontweight="bold")
        ax.set_xlabel("retained RGs", labelpad=1)
        if col == 0:
            ax.set_ylabel("bound $z{+}U$", labelpad=1)
        ax.grid(True, which="major", linewidth=0.3, alpha=0.4)
        ax = axes[1][col]
        for layout in LAYOUTS:
            g = df[df.layout == layout].groupby("area_label").duckdb_returned_bytes.mean() / 1e6
            ax.plot(range(len(AREAS)), [g[a] for a in AREAS], color=COLORS[layout], marker=MARKERS[layout],
                    markersize=2.5, linewidth=0.9, label=layout)
        ax.set_yscale("log")
        lo = min(l.get_ydata().min() for l in ax.get_lines()); hi = max(l.get_ydata().max() for l in ax.get_lines())
        ax.set_ylim(10 ** np.floor(np.log10(lo)), 10 ** np.ceil(np.log10(hi)))
        ax.set_xticks(range(len(AREAS)))
        ax.set_xticklabels(AREAS)
        ax.set_xlabel("query area", labelpad=1)
        if col == 0:
            ax.set_ylabel("MB read / query", labelpad=1)
        ax.grid(True, which="major", linewidth=0.3, alpha=0.4)
    handles, labels = axes[1][0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.06), frameon=False,
               columnspacing=1.0, handlelength=1.6, handletextpad=0.4)
    fig.tight_layout(pad=0.2, h_pad=0.4, w_pad=0.6)
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(out.with_suffix(".png"), bbox_inches="tight", pad_inches=0.01, dpi=200)
    plt.close(fig)


def fmt_int(v: float) -> str:
    return f"{int(round(v)):,}".replace(",", "{,}")


def regret_text(sel, best, metric_cols):
    parts = []
    for col, short in metric_cols:
        r = (sel[col] - best[col]) / best[col] if best[col] else 0.0
        parts.append(f"{100 * r:+.1f}" if abs(r) >= 0.0005 else "0")
    return "/".join(parts)


def table(runs, summaries, out: Path) -> dict:
    stats = {}
    lines = [r"\begin{tabular}{@{}l" + "rrr" * len(runs) + r"@{}}", r"\toprule"]
    lines.append(" & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{name}}}" for name, _ in runs) + r" \\")
    lines.append("".join(rf"\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(runs))))
    lines.append("Layout & " + " & ".join("RGs & pages & GB" for _ in runs) + r" \\")
    lines.append(r"\midrule")
    totals = []
    for name, df in runs:
        h = df[df.split == "heldout"].groupby("layout")[[m for m, _ in METRICS]].sum()
        totals.append(h)
        stats[name] = {"heldout_queries": int(df[df.split == "heldout"].query_id.nunique()),
                       "totals": h.to_dict(orient="index")}
    for layout in LAYOUTS:
        cells = []
        for h in totals:
            for m, _ in METRICS:
                v = h.loc[layout, m]
                best = h.loc[list(SFC), m].min()
                s = f"{v / 1e9:.2f}" if m == "duckdb_returned_bytes" else fmt_int(v)
                cells.append(rf"\textbf{{{s}}}" if layout != "INGEST" and v == best else s)
        lines.append(layout + " & " + " & ".join(cells) + r" \\")
    lines.append(r"\midrule")
    picks = {k: [s["selectors"]["rgs_retained"]["methods"][k]["selected_layout"] for s in summaries] for k in ("score_l6", "score_l8", "score_l10")}
    s8 = r"$\mathrm{Score}_8$, $\mathrm{Score}_{10}$" if picks["score_l8"] == picks["score_l10"] else r"$\mathrm{Score}_8$"
    selectors = (("score_l8", s8), ("score_l6", r"$\mathrm{Score}_6$"), ("crossing_x", r"$X$"))
    for key, label in selectors:
        cells = []
        for (name, df), h, summ in zip(runs, totals, summaries):
            pick = summ["selectors"]["rgs_retained"]["methods"][key]["selected_layout"]
            best = {m: h.loc[list(SFC), m].min() for m, _ in METRICS}
            sel = {m: h.loc[pick, m] for m, _ in METRICS}
            reg = [(sel[m] - best[m]) / best[m] for m, _ in METRICS]
            stats[name].setdefault("selectors", {})[key] = {"pick": pick, "regret": reg}
            cells.append(rf"\multicolumn{{3}}{{c}}{{{pick} ({'/'.join(f'{100 * r:+.0f}' if abs(r) >= 0.005 else '0' for r in reg)})}}")
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out.write_text("\n".join(lines) + "\n")
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--names", nargs="+")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "eval-parquet" / "figs")
    ap.add_argument("--paper", action="store_true")
    args = ap.parse_args()
    names = args.names or [p.name for p in args.runs]
    runs = [(n, load(p)) for n, p in zip(names, args.runs)]
    summaries = [json.loads((p / "summary.json").read_text()) for p in args.runs]
    args.out.mkdir(parents=True, exist_ok=True)
    figure(runs, args.out / "eval_pq")
    stats = table(runs, summaries, args.out / "table_pq_paper.tex")
    (args.out / "table_pq_stats.json").write_text(json.dumps(stats, indent=1, default=float))
    print(json.dumps(stats, indent=1, default=float))
    if args.paper:
        shutil.copy(args.out / "eval_pq.pdf", ROOT / "paper" / "figs" / "eval_pq.pdf")
        print("copied to paper/figs/eval_pq.pdf (the table is pasted inline into Section 6 of paper/paper.tex)")


if __name__ == "__main__":
    main()
