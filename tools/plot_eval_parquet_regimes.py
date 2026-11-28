#!/usr/bin/env python3
"""Figure and table for the Section 6.3 regime experiments.

Reads the `analysis.json` files written by tools/eval_parquet_regimes.py and
writes (1) a regime map: for each query aspect ratio and RG size kappa, the
layout that retains the fewest held-out RGs, shaded by its margin and marked
where the crossing count X or Score_p picks another layout; and (2) a LaTeX
table of each selector's hit rate and mean regret over random workload mixes.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts" / "eval-parquet-regimes"

# Paper palette (paper/generate_demos.py COLORS): LEX green, ZC orange, HC blue.
COLORS = {"LINEAR": "#31816A", "ZORDER": "#C67520", "HILBERT": "#276A9C"}
SHORT = {"LINEAR": "L", "ZORDER": "Z", "HILBERT": "H"}
ASPECTS = ("1/64", "1/16", "1/4", "1", "4", "16", "64")
KAPPAS = (4096, 16384, 65536, 122880, 1048576)
KAPPA_LABEL = {4096: "4K", 16384: "16K", 65536: "64K", 122880: "120K", 1048576: "1M"}
PANELS = (("nyc", "NYC"), ("nyc_runs", "NYC, 31 runs"), ("tpch", "TPC-H"))
P_BITS = {"nyc": 16, "nyc_runs": 16, "tpch": 12, "tpch_runs": 12}
MARGIN_BINS = ((0.05, 0.35), (0.20, 0.65), (float("inf"), 1.0))  # (upper margin, colour weight)


def load(name: str, root: Path = ART) -> Dict:
    return json.loads((root / name / "analysis.json").read_text())


def shade(color: str, weight: float) -> Tuple[float, float, float]:
    r, g, b = to_rgb(color)
    return (1 - weight + weight * r, 1 - weight + weight * g, 1 - weight + weight * b)


def cell_style(rec: Dict) -> Tuple[Tuple[float, float, float], bool]:
    """Fill colour of a regime cell, and whether its top layouts tie."""
    tot = sorted(rec["totals"].values())
    if tot[1] - tot[0] <= 1e-9 * max(1.0, tot[0]):
        return (0.86, 0.86, 0.86), True
    weight = next(w for upper, w in MARGIN_BINS if rec["margin"] < upper)
    return shade(COLORS[rec["winner"]], weight), False


def misses(rec: Dict, selector: str) -> bool:
    return rec["selectors"][selector]["hit"] < 0.5


def figure(out: Path, root: Path = ART, png: Path | None = None) -> Dict[str, List[str]]:
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(1, len(PANELS), figsize=(3.33, 2.05), sharey=True)
    fig.subplots_adjust(left=0.135, right=0.995, top=0.915, bottom=0.36, wspace=0.08)
    marks: Dict[str, List[str]] = {"x": [], "score": [], "tie": []}
    for ax, (name, title) in zip(axes, PANELS):
        a = load(name, root)
        score = f"score_l{P_BITS[name]}"
        for j, k in enumerate(KAPPAS):
            for i, asp in enumerate(ASPECTS):
                rec = a["per_aspect"][str(k)][asp]
                face, tie = cell_style(rec)
                ax.add_patch(Rectangle((j, i), 1, 1, facecolor=face, edgecolor="white", lw=0.8))
                where = f"{name}|{k}|{asp}"
                if tie:
                    marks["tie"].append(where)
                    ax.text(j + 0.5, i + 0.5, "=", ha="center", va="center", fontsize=6.5, color="0.35")
                    continue
                x_miss, s_miss = misses(rec, "x"), misses(rec, score)
                if x_miss:
                    marks["x"].append(where)
                if s_miss:
                    marks["score"].append(where)
                if x_miss:
                    ax.plot(j + (0.32 if s_miss else 0.5), i + 0.5, marker="x", ms=3.6, mew=0.9, color="black")
                if s_miss:
                    ax.plot(j + (0.7 if x_miss else 0.5), i + 0.5, marker="o", ms=3.4, mew=0.9, mfc="none",
                            color="black")
        ax.set_xlim(0, len(KAPPAS))
        ax.set_ylim(0, len(ASPECTS))
        ax.set_xticks([j + 0.5 for j in range(len(KAPPAS))])
        ax.set_xticklabels([KAPPA_LABEL[k] for k in KAPPAS], rotation=90)
        ax.set_yticks([i + 0.5 for i in range(len(ASPECTS))])
        ax.set_yticklabels(ASPECTS)
        ax.tick_params(length=0, pad=1.5)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, pad=2.5)
        ax.set_aspect("auto")
    axes[0].set_ylabel("aspect ratio $w/h$", labelpad=1)
    fig.text(0.565, 0.175, r"RG size $\kappa_t$ (rows)", ha="center", va="center")
    layouts = [Patch(facecolor=COLORS[L], edgecolor="none", label=L) for L in ("LINEAR", "ZORDER", "HILBERT")]
    margins = [Patch(facecolor=shade("#555555", w), edgecolor="none", label=lab)
               for (_, w), lab in zip(MARGIN_BINS, ("margin <5%", "5–20%", r"$\geq$20%"))]
    marks_h = [Line2D([], [], marker="x", ms=3.6, mew=0.9, color="black", ls="none", label="$X$ misses"),
               Line2D([], [], marker="o", ms=3.4, mew=0.9, mfc="none", color="black", ls="none",
                      label=r"Score$_p$ misses")]
    # Legend fills column by column: rows are (layouts + X) and (margins + Score_p).
    handles = [h for pair in zip(layouts + marks_h[:1], margins + marks_h[1:]) for h in pair]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.53, -0.012),
               handlelength=1.1, handletextpad=0.35, columnspacing=0.8, borderaxespad=0.1, labelspacing=0.25)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    if png is not None:
        fig.savefig(png, dpi=300)
    plt.close(fig)
    return marks


TABLE_COLUMNS = (("nyc", 1048576), ("nyc_runs", 16384), ("nyc_runs", 122880), ("tpch", 16384), ("tpch", 122880))
TABLE_ROWS = (("best_fixed", "Best fixed layout"), ("x", "$X$"), ("sa", "Local-cost estimate"),
              ("ut", "$U_t$"), ("sample_0.01", "1\\% sample"), ("score_l10", "$\\mathrm{Score}_{10}$"),
              ("score_lp", "$\\mathrm{Score}_p$"), ("oracle", "Oracle"))


def selector_cell(sel: Dict[str, Dict], key: str, name: str) -> Tuple[float, float]:
    if key == "best_fixed":
        rec = max((v for s, v in sel.items() if s.startswith("fixed_")), key=lambda v: v["hit"])
    elif key == "score_lp":
        rec = sel[f"score_l{P_BITS[name]}"]
    else:
        rec = sel[key]
    return 100 * rec["hit"], 100 * rec["regret_mean"]


def table(out: Path, root: Path = ART) -> str:
    data = {name: load(name, root) for name in {n for n, _ in TABLE_COLUMNS}}
    shares = []
    for name, k in TABLE_COLUMNS:
        ws = data[name]["mixes"][str(k)]["winner_share"]
        shares.append(" ".join(f"{SHORT[L]}{round(100 * v)}" for L, v in ws.items() if round(100 * v) > 0))
    lines = [
        "\\begin{table}[t]",
        "  \\centering",
        "  \\caption{Selectors on 2,000 random workload mixes: held-out hit rate",
        "  (\\%) and mean regret in retained RGs (\\%, in parentheses). The",
        "  second header row gives the share of mixes that each layout wins",
        "  (L/Z/H: LINEAR/ZORDER/HILBERT); $p=16$ on NYC and 12 on TPC-H.}",
        "  \\label{tab:eval_pq_mixes}",
        "  \\footnotesize",
        "  \\setlength{\\tabcolsep}{2.2pt}",
        "  \\begin{tabular}{@{}lrrrrr@{}}",
        "  \\toprule",
        "   & NYC & \\multicolumn{2}{c}{NYC, 31 runs} & \\multicolumn{2}{c}{TPC-H} \\\\",
        "  \\cmidrule(lr){2-2}\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}",
        "  $\\kappa_t$ & " + " & ".join(KAPPA_LABEL[k] for _, k in TABLE_COLUMNS) + " \\\\",
        "  Winners & " + " & ".join(shares) + " \\\\",
        "  \\midrule",
    ]
    best = {}
    for name, k in TABLE_COLUMNS:
        sel = data[name]["mixes"][str(k)]["selectors"]
        best[(name, k)] = max(selector_cell(sel, key, name)[0] for key, _ in TABLE_ROWS if key != "oracle")
    for key, label in TABLE_ROWS:
        cells = []
        for name, k in TABLE_COLUMNS:
            hit, reg = selector_cell(data[name]["mixes"][str(k)]["selectors"], key, name)
            cell = f"{hit:.0f} ({reg:.1f})"
            cells.append(cell)
        if key == "oracle":
            lines.append("  \\midrule")
        lines.append(f"  {label} & " + " & ".join(cells) + " \\\\")
    lines += ["  \\bottomrule", "  \\end{tabular}", "\\end{table}", ""]
    text = "\n".join(lines)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return text


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=ART)
    ap.add_argument("--figure", type=Path, default=ROOT / "paper" / "figs" / "eval_pq_regime.pdf")
    ap.add_argument("--png", type=Path)
    ap.add_argument("--table", type=Path, default=ART / "tab_eval_pq_mixes.tex")
    args = ap.parse_args(argv)
    marks = figure(args.figure, args.root, args.png)
    print(f"wrote {args.figure}; X misses {len(marks['x'])}, Score_p misses {marks['score']}, ties {len(marks['tie'])}")
    print(table(args.table, args.root))


if __name__ == "__main__":
    main()
