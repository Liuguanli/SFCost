"""Tables and figures for Section 6.2 from tools.eval_rankspace_bounds outputs.

Only measured node reads A and computed bounds are reported; nothing is timed.
The packed trees are those of the rank-space R-tree (RSR), so A is what RSR reads.
RSR (rsr_bound) is Equation eq:rsr_lemma1 without a cap, 1+sum_t(ceil(k/kappa_t)+4 lambda_t),
at the answer count k of each query, with lambda_t, the most level-t MBRs that one grid line
meets, measured on each tree by tools.eval_rsr_lines (TAG/rsr_lines.json); it is the dotted
line of Figure fig:rankspace_bounds (rankspace_rsr_bound in paper/generate_demos.py). The
query CSV files also hold a qi_rate column (the RSR rate with all constants set to one),
which is not reported.

  sfc_crossings_lib/.venv/bin/python -m tools.plot_eval_rankspace --tag smoke_1m \
      --sweep osm:HC --sensitivity osm:HC --paper

An empty --sweep or --sensitivity skips that figure, and --paper SUFFIX copies
to paper/figs/eval_rs_{sweep,sensitivity}SUFFIX.pdf: for example,
--sweep osm:HC --sensitivity --paper _osm writes only eval_rs_sweep_osm.pdf.

--row draws, for the swept queries of each run, A, U_pi(Q;H), and RSR against the answer
count k, one panel per run (three or four) with shared axes, and the legend above
them (into artifacts/eval-rankspace/sweep_row; --paper copies them to
paper/figs/eval_rs_sweep_{DATASET,legend}SUFFIX.pdf):

  sfc_crossings_lib/.venv/bin/python -m tools.plot_eval_rankspace \
      --row tiger_full:tiger:HC osm_62m:osm:HC nyc_62m:nyc:HC aus_62m:aus:HC --paper

--row ... --maps draws the earlier row instead: for each run, the level-2 MBRs in
rank space, with the reads along the two sweep lines in the margins (see PANELS;
into artifacts/eval-rankspace/sweep_row_maps). It rebuilds every tree.

--row ... --both draws both rows of Figure fig:eval_rs_sweep: the k panels as above, the map
panels (--paper copies them to paper/figs/eval_rs_sweep_DATASET_mapsSUFFIX.pdf), and one legend
for both rows, with lines and dots (eval_rs_sweep_legendSUFFIX.pdf). Row panels are named by
dataset (NAMES).

Both --row and a --tag run print the sweep numbers that Section 6.2.4 cites (sweep_stats).

--space data draws the map panels in the records' own coordinates (longitude and
latitude; Tiger and OSM cropped to the lower 48 states, NYC to Manhattan, AUS to
the mainland and Tasmania; see DATA_VIEW) instead of rank space: each rank range becomes the range of its records'
values, so the rank-space square queries become rectangles of varying size, and the
marginal plots are placed at the query centres. Map rows then go to
artifacts/eval-rankspace/sweep_row_data, and column panels get a _data suffix.
"""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from tools.eval_rankspace_bounds import DEFAULT, OUT, PackedTree, RankSpace, load_points  # noqa: E402
from tools.paper_fonts import PLOT_SIZES, rc as paper_rc  # noqa: E402

PAPER_FIGS = Path(__file__).resolve().parents[1] / "paper" / "figs"
NAMES = {"uniform": "Uniform", "skew": "Skew", "osm": "OSM", "tiger": "Tiger", "nyc": "NYC", "aus": "AUS"}
RSR_COLOR = "#DC267F"  # the dotted RSR line of Figure fig:rankspace_bounds (RSR_COLOR in paper/generate_demos.py)
LINES = [
    ("A", "actual reads $A$", dict(color="black", lw=1.2)),
    ("U_k", "ours, $U_\\pi(Q;k)$", dict(color="tab:blue", lw=0.9)),
    ("U_H", "ours, $U_\\pi(Q;\\mathcal{H})$", dict(color="tab:green", lw=0.9, ls="--")),
    ("allpos", "ours, all-position", dict(color="tab:purple", lw=0.9, ls=":")),
    ("RSR", "RSR", dict(color=RSR_COLOR, lw=1.1, ls=(0, (1, 1.3)))),
]
# Figures show our tightest bound, U_pi(Q;H), and RSR; the tables keep U_pi(Q;k) and the all-position bound.
FIGURE_LINES = ("A", "U_H", "RSR")
# Panels of node reads against the answer count k, one per run in a row across the page (four at
# 0.245 of a 7in text width), all with the same geometry so that their axes line up; one dot per
# swept query and series.
K_PANEL = {"size": (1.71, 1.62), "left": 0.38, "right": 0.07, "bottom": 0.33, "top": 0.05}
POINTS = {"A": dict(color="black", s=1.4, zorder=3), "U_H": dict(color="tab:green", s=1.4, zorder=2),
          "RSR": dict(color=RSR_COLOR, s=1.4, zorder=1)}
STYLE = {"axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
         "xtick.minor.width": 0.4, "ytick.minor.width": 0.4}
# One panel of a row across the page, in inches: three panels at 0.325 or four at 0.245 of a 7in
# text width, with a main plot of about the same shape, the relative sizes of the main plot and of
# the top and right node-read strips, the ticks of the main plot (rank fractions, or a locator for
# degrees), and the label of the strips (four panels leave no room for "node reads" under the right
# strip, or for three degree labels along an axis). The top strip is tall enough to label every
# decade of reads; the narrower right strip labels the odd decades, clear of the main plot's labels.
PANELS = {3: {"size": (2.27, 2.15), "left": 0.40, "right": 0.04, "bottom": 0.37, "top": 0.04,
              "ratios": (2.0, 0.95, 0.95),
              "ticks": (0, 0.2, 0.4, 0.6, 0.8), "geo_ticks": {"nbins": 3, "steps": [1, 2, 2.5, 5, 10]},
              "reads": "node reads"},
          4: {"size": (1.71, 1.76), "left": 0.40, "right": 0.04, "bottom": 0.38, "top": 0.04,
              "ratios": (2.0, 1.4, 1.25),
              "ticks": (0, 0.4, 0.8), "geo_ticks": {"nbins": 2, "steps": [1, 2, 4, 5, 10]},
              "reads": "reads"}}
# --space data, geographic sets: (factor to degrees, (lon min, lon max, lat min, lat max) shown). Tiger
# and OSM show the lower 48 states (98.6% and 98.0% of the 62.2M records; Alaska, Hawaii, and the
# territories are cut); NYC shows Manhattan and its surroundings (95.6% of the records; the rest of
# NYC_BBOX is sparse); AUS shows the mainland and Tasmania (99.8%; the outer islands are cut).
# Other sets show their whole range.
LOWER_48 = (-125.0, -66.5, 24.3, 49.5)
MANHATTAN = (-74.04, -73.905, 40.68, 40.83)
AUSTRALIA = (112.5, 154.0, -44.0, -9.0)
DATA_VIEW = {"tiger": (1e-6, LOWER_48), "osm": (1.0, LOWER_48), "nyc": (1.0, MANHATTAN),
             "aus": (1.0, AUSTRALIA)}


def plot_style():
    """Thin lines (STYLE), with text in the paper's fonts and sizes."""
    return {**paper_rc(**PLOT_SIZES), **STYLE}


def rsr_bound(levels, k):
    """RSR: the root plus, per level, the nodes inside Q (ceil(k/kappa_t)) and those meeting the
    lines of its four sides (4 lambda_t), with no cap. It depends on Q only through k."""
    k = np.asarray(k, dtype=np.int64)
    total = np.ones_like(k)
    for level in levels:
        total += -(-k // level["capacity"]) + 4 * level["line_nodes"]
    return total


def load(tag):
    out_dir = OUT / tag
    summary = json.loads((out_dir / "summary.json").read_text())
    df = pd.concat([pd.read_csv(out_dir / f"queries_{d}.csv") for d in summary["datasets"]],
                   ignore_index=True)
    h = summary["default"].get("h", DEFAULT["h"])  # 11 for the 62.2M records of full Tiger
    df["U_K"] = df[f"U_K_h{h}"]
    df["U_H"] = df[f"U_H_h{h}"]
    n = int(summary["n"])
    assert all(entry["bits"] == (n - 1).bit_length() for entry in summary["datasets"].values())
    lines = json.loads((out_dir / "rsr_lines.json").read_text())["trees"]
    df["RSR"] = 0
    for (name, curve, fanout), rows in df.groupby(["dataset", "curve", "B"]).groups.items():
        key = f"{curve}_B{fanout}"
        levels = lines[name][key]
        assert ([(lv["capacity"], lv["nodes"]) for lv in levels]
                == [(lv["capacity"], lv["nodes"]) for lv in summary["datasets"][name]["trees"][key]["levels"]])
        df.loc[rows, "RSR"] = rsr_bound(levels, df.loc[rows, "k"].to_numpy())
    return summary, df


def summarize(summary, df):
    """One row per (dataset, curve) at the default fanout; violations over all fanouts."""
    fanout, rows = DEFAULT["B"], []
    for name, entry in summary["datasets"].items():
        for curve in summary["curves"]:
            stats = entry["trees"][f"{curve}_B{fanout}"]
            leaf = stats["levels"][0]
            g = df[(df.dataset == name) & (df.curve == curve) & (df.B == fanout)]
            base = g[(g.area == DEFAULT["area"]) & (g.aspect == DEFAULT["aspect"])]
            grid, follow = base[base.workload == "grid"], base[base.workload == "follow"]
            proved = sum(v for key, counts in entry["violations"].items() if key.startswith(f"{curve}_")
                         for v in counts.values())
            rows.append({
                "dataset": NAMES.get(name, name), "curve": curve, "H": stats["height"],
                "leaves": leaf["nodes"], "leaf_area": leaf["area_sum"], "leaf_perim": leaf["perimeter_sum"],
                "k_grid": grid.k.mean(), "A_grid": grid.A.mean(), "Aleaf_grid": grid.A_leaf.mean(),
                "k_follow": follow.k.mean(), "A_follow": follow.A.mean(),
                "queries": len(g), "proved_violations": proved,
                "Uk_mean": (g.U_k / g.A).mean(), "Uk_p95": (g.U_k / g.A).quantile(0.95),
                "Uk_max": (g.U_k / g.A).max(),
                "UK_mean": (g.U_K / g.A).mean(),
                "UH_mean": (g.U_H / g.A).mean(), "UH_p95": (g.U_H / g.A).quantile(0.95),
                "UH_max": (g.U_H / g.A).max(),
                "allpos_mean": (g.allpos / g.A).mean(),
                "RSR_mean": (g.RSR / g.A).mean(), "RSR_min": (g.RSR / g.A).min(),
                "RSR_below": int((g.RSR < g.A).sum()),
                "Uk_above_RSR": int((g.U_k > g.RSR).sum()), "UH_above_RSR": int((g.U_H > g.RSR).sum()),
                "allpos_above_RSR": int((g.allpos > g.RSR).sum()),
                "RSR_over_UH_mean": (g.RSR / g.U_H).mean(), "RSR_over_UH_min": (g.RSR / g.U_H).min(),
            })
    return pd.DataFrame(rows)


def latex_tables(table):
    io = ["\\begin{tabular}{@{}llrrrrr@{}}", "\\toprule",
          "Data & $\\pi$ & leaf area & leaf perim. & $k$ & $A$ & leaf reads \\\\", "\\midrule"]
    tight = ["\\begin{tabular}{@{}llrrrr@{}}", "\\toprule",
             "Data & $\\pi$ & $U_\\pi(Q;k)/A$ & $U_\\pi(Q;\\mathcal{H})/A$ & all-pos./$A$ & RSR$/A$ \\\\",
             "\\midrule"]
    paper = ["\\begin{tabular}{@{}llrrrrrr@{}}", "\\toprule",
             "& & \\multicolumn{2}{c}{Leaf boxes} & & \\multicolumn{3}{c}{Mean $U/A$} \\\\",
             "\\cmidrule(lr){3-4}\\cmidrule(l){6-8}",
             "Data & $\\pi$ & area & perim. & $A$ & $U_\\pi(Q;k)$ & $U_\\pi(Q;\\mathcal{H})$ & RSR \\\\",
             "\\midrule"]
    for _, r in table.iterrows():
        io.append(f"{r.dataset} & {r.curve} & {r.leaf_area:.2f} & {r.leaf_perim:.1f} & "
                  f"{r.k_grid:.0f} & {r.A_grid:.1f} & {r.Aleaf_grid:.1f} \\\\")
        tight.append(f"{r.dataset} & {r.curve} & {r.Uk_mean:.1f} ({r.Uk_p95:.1f}) & "
                     f"{r.UH_mean:.1f} ({r.UH_p95:.1f}) & {r.allpos_mean:.0f} & {r.RSR_mean:.0f} \\\\")
        paper.append(f"{r.dataset} & {r.curve} & {r.leaf_area:.2f} & {r.leaf_perim:.0f} & "
                     f"{r.A_grid:.1f} & {r.Uk_mean:.1f} & {r.UH_mean:.1f} & {r.RSR_mean:.0f} \\\\")
    for block in (io, tight, paper):
        block += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(io) + "\n", "\n".join(tight) + "\n", "\n".join(paper) + "\n"


def _legend_handles(columns, keep=None, points=False):
    """Legend entries of LINES, as dots (POINTS) for the k panels, or with points="both" as lines
    with a dot for a figure that holds both kinds of panels."""
    def handle(col, label, style):
        if points == "both":
            return Line2D([], [], label=label, marker="o", ms=3.0, mew=0, **style)
        if points:
            return Line2D([], [], label=label, ls="none", marker="o", ms=3.0, mew=0, color=POINTS[col]["color"])
        return Line2D([], [], label=label, **style)
    return [handle(col, label, style)
            for col, label, style in LINES if col in columns and (keep is None or col in keep)]


def _sweep_rows(df, name, curve):
    g = df[(df.dataset == name) & (df.curve == curve) & (df.B == DEFAULT["B"]) & (df.workload == "sweep")]
    return g[g.axis == "x"].sort_values("x1"), g[g.axis == "y"].sort_values("y1")


def sweep_frame(name, curve, n, gx, gy, space="rank"):
    """What one sweep panel shows: sampled records, level-2 MBRs, the two sweep bands, and the
    centres of the swept queries, in rank space (ranks / n) or in the records' own coordinates."""
    x, y, _ = load_points(name, n)
    rank_space = RankSpace(x, y)
    del x, y
    tree = PackedTree(rank_space, curve, DEFAULT["B"])
    level = tree.levels[min(1, len(tree.levels) - 1)]
    a, b, c, d = (np.asarray(level[key]) for key in ("minx", "miny", "maxx", "maxy"))
    sample = np.random.default_rng(0).choice(n, min(n, 30_000), replace=False)
    rx, ry = rank_space.rx[sample], rank_space.ry[sample]
    fy1, fy2 = int(gx.y1.iloc[0]), int(gx.y2.iloc[0])  # rows [fy1, fy2) of the x-sweep
    fx1, fx2 = int(gy.x1.iloc[0]), int(gy.x2.iloc[0])  # columns [fx1, fx2) of the y-sweep
    if space == "rank":
        return {"points": (rx / n, ry / n), "boxes": (a / n, b / n, (c + 1) / n, (d + 1) / n),
                "bands": ((fy1 / n, fy2 / n), (fx1 / n, fx2 / n)),
                "centres": ((gx.x1 + gx.x2).to_numpy() / 2 / n, (gy.y1 + gy.y2).to_numpy() / 2 / n),
                "view": (0.0, 1.0, 0.0, 1.0), "labels": ("$x$ rank / $n$", "$y$ rank / $n$"), "geo": False,
                "min_band_pt": 0.0}
    # Rank r holds the r-th smallest value, so a rank range maps to the values of its records.
    geo = name in DATA_VIEW
    scale, view = DATA_VIEW.get(name, (1.0, None))
    X = lambda r: rank_space.sx[np.asarray(r)] * scale
    Y = lambda r: rank_space.sy[np.asarray(r)] * scale
    if view is None:
        view = (X(0), X(n - 1), Y(0), Y(n - 1))
    return {"points": (X(rx), Y(ry)), "boxes": (X(a), Y(b), X(c), Y(d)),
            "bands": ((Y(fy1), Y(fy2 - 1)), (X(fx1), X(fx2 - 1))),
            "centres": ((X(gx.x1) + X(gx.x2 - 1)) / 2, (Y(gy.y1) + Y(gy.y2 - 1)) / 2),
            "view": view, "labels": ("longitude", "latitude") if geo else ("$x$", "$y$"), "geo": geo,
            "min_band_pt": 0.8, "points_kw": {"s": 0.3, "c": "0.25"}, "boxes_kw": {"alpha": 0.45}}


def _degrees(axis):
    """Tick labels such as 120°W or 40.75°N."""
    signs = ("W", "E") if axis == "x" else ("S", "N")
    return matplotlib.ticker.FuncFormatter(
        lambda v, _: f"{abs(v):.2f}".rstrip("0").rstrip(".") + "°" + (signs[v > 0] if round(v, 2) else ""))


class _Decades(matplotlib.ticker.LogFormatterSciNotation):
    """Labels 10^d as the log axes of the k panels do, but only for d = start + i * every."""

    def __init__(self, every, start=0):
        super().__init__()
        self.every, self.start = every, start

    def __call__(self, x, pos=None):
        return super().__call__(x, pos) if (round(np.log10(x)) - self.start) % self.every == 0 else ""


def _decade_ticks(axis, every, start=0):
    """A major tick at every decade of a log axis, labelled at 10^start and every every-th decade
    from it, and minor ticks at 2 to 9 times each decade, so that values can be read off a strip."""
    low, high = axis.get_view_interval()
    first, last = int(np.ceil(np.log10(low) - 1e-9)), int(np.floor(np.log10(high) + 1e-9))
    axis.set_major_locator(matplotlib.ticker.FixedLocator([10.0 ** d for d in range(first, last + 1)]))
    axis.set_major_formatter(_Decades(every, start))
    axis.set_minor_locator(matplotlib.ticker.FixedLocator(
        [m * 10.0 ** d for d in range(first - 1, last + 1) for m in range(2, 10) if low <= m * 10.0 ** d <= high]))


def draw_sweep(frame, gx, gy, path, panel=False, reads=None, title=None):
    """Marginal sweep plot: data and level-2 MBRs; x-sweep on top, y-sweep on the right.

    panel (True, or one of PANELS) draws one panel of a row across the page: no legend, and the
    same geometry for every panel; reads fixes the limits of the node-read axes; title names the
    panel in the free corner above the y-sweep."""
    layout = PANELS[3] if panel is True else panel
    with plt.rc_context(plot_style()):
        if panel:
            (width, height), pad = layout["size"], layout
            main_ratio, top_ratio, right_ratio = layout["ratios"]
            fig = plt.figure(figsize=(width, height))
            grid = fig.add_gridspec(2, 2, width_ratios=[main_ratio, right_ratio],
                                    height_ratios=[top_ratio, main_ratio],
                                    wspace=0.06, hspace=0.06, left=pad["left"] / width,
                                    right=1 - pad["right"] / width, bottom=pad["bottom"] / height,
                                    top=1 - pad["top"] / height)
        else:
            fig = plt.figure(figsize=(3.33, 3.0))
            grid = fig.add_gridspec(2, 2, width_ratios=[2.0, 1.1], height_ratios=[1.1, 2.0],
                                    wspace=0.05, hspace=0.05, left=0.12, right=0.98, bottom=0.11, top=0.98)
        main = fig.add_subplot(grid[1, 0])
        top = fig.add_subplot(grid[0, 0], sharex=main)
        right = fig.add_subplot(grid[1, 1], sharey=main)
        main.scatter(*frame["points"], **{"s": 0.2, "c": "0.6", "lw": 0, **frame.get("points_kw", {})},
                     rasterized=True)
        x0, y0, x1, y1 = frame["boxes"]
        boxes = [Rectangle((a, b), c - a, d - b) for a, b, c, d in zip(x0, y0, x1, y1)]
        main.add_collection(PatchCollection(boxes, **{"facecolor": "none", "edgecolor": "tab:blue",
                                                      "lw": 0.35 if len(boxes) < 300 else 0.15,
                                                      **frame.get("boxes_kw", {})}))
        vx0, vx1, vy0, vy1 = frame["view"]
        # A band holds 1% of the records; in real coordinates it can be far thinner than a
        # hairline, so it is drawn at least min_band_pt wide.
        box = main.get_position()
        per_pt = ((vy1 - vy0) / (box.height * fig.get_figheight() * 72),
                  (vx1 - vx0) / (box.width * fig.get_figwidth() * 72))
        for (lo, hi), unit, span in zip(frame["bands"], per_pt, (main.axhspan, main.axvspan)):
            pad_ = max(0.0, frame["min_band_pt"] * unit - (hi - lo)) / 2
            span(lo - pad_, hi + pad_, color="tab:red", alpha=0.5, lw=0)
        main.set_xlim(vx0, vx1)
        main.set_ylim(vy0, vy1)
        labelpad = 1 if panel else None
        xlabel, ylabel = frame["labels"]
        main.set_xlabel(xlabel, labelpad=labelpad)
        main.set_ylabel(ylabel, labelpad=labelpad)
        if panel:
            for ax in (main, top, right):
                ax.tick_params(pad=2)
        if frame["geo"]:
            geo_ticks = (layout if panel else PANELS[3])["geo_ticks"]
            for axis, letter in ((main.xaxis, "x"), (main.yaxis, "y")):
                axis.set_major_locator(matplotlib.ticker.MaxNLocator(**geo_ticks))
                axis.set_major_formatter(_degrees(letter))
            # Degree labels are wider than rank fractions; set them along the axis, as on maps.
            main.tick_params(axis="y", labelrotation=90)
            plt.setp(main.get_yticklabels(), va="center")
        else:
            ticks = layout["ticks"] if panel else (0, 0.2, 0.4, 0.6, 0.8)
            main.set_xticks(ticks)
            main.set_yticks(ticks)
        cx, cy = frame["centres"]
        for col, _, style in LINES:
            if col not in FIGURE_LINES:
                continue
            top.plot(cx, gx[col], **style)
            right.plot(gy[col], cy, **style)
        top.set_yscale("log")
        right.set_xscale("log")
        if reads is not None:
            top.set_ylim(*reads)
            right.set_xlim(*reads)
        if panel:
            _decade_ticks(top.yaxis, every=1)
            _decade_ticks(right.xaxis, every=2, start=1)
        reads_label = layout["reads"] if panel else "node reads"
        top.set_ylabel(reads_label, labelpad=labelpad)
        right.set_xlabel(reads_label, labelpad=labelpad)
        top.tick_params(labelbottom=False)
        right.tick_params(labelleft=False)
        for ax in (top, right):
            ax.grid(True, which="major", lw=0.3, alpha=0.5)
        if not panel:
            legend = fig.add_subplot(grid[0, 1])
            legend.axis("off")
            legend.legend(handles=_legend_handles(gx.columns, FIGURE_LINES), loc="center", frameon=False,
                          handlelength=1.8, borderaxespad=0, labelspacing=0.3)
        elif title:
            corner = fig.add_subplot(grid[0, 1])
            corner.axis("off")
            corner.text(0.5, 0.5, title, ha="center", va="center", transform=corner.transAxes)
        fig.savefig(path, dpi=300)
        plt.close(fig)


def sweep_figure(df, name, curve, n, path, panel=False, reads=None, space="rank", title=None):
    gx, gy = _sweep_rows(df, name, curve)
    draw_sweep(sweep_frame(name, curve, n, gx, gy, space), gx, gy, path, panel, reads, title)


def legend_strip(columns, path, points=False):
    """The legend of the sweep panels as one line, to set above a row of panels (points as in
    _legend_handles)."""
    dots = points is True
    with plt.rc_context(plot_style()):
        fig = plt.figure(figsize=(7.0, 0.2))
        fig.legend(handles=_legend_handles(columns, FIGURE_LINES, points), loc="center", ncol=4,
                   frameon=False, handlelength=1.0 if dots else 2.2, handletextpad=0.3 if dots else 0.8,
                   columnspacing=1.8, borderpad=0.35, borderaxespad=0)
        fig.savefig(path, bbox_inches="tight", pad_inches=0.01)
        plt.close(fig)


def k_panel(g, path, reads, answers, title=None):
    """A, U_pi(Q;H), and RSR of every swept query against its answer count k. The k axis is
    logarithmic from 1 on and linear below, so that queries without answers sit at k = 0. title
    names the panel in its bottom right corner, which no swept query reaches (RSR fills the top)."""
    width, height = K_PANEL["size"]
    with plt.rc_context(plot_style()):
        fig = plt.figure(figsize=(width, height))
        ax = fig.add_axes([K_PANEL["left"] / width, K_PANEL["bottom"] / height,
                           1 - (K_PANEL["left"] + K_PANEL["right"]) / width,
                           1 - (K_PANEL["bottom"] + K_PANEL["top"]) / height])
        for col in FIGURE_LINES:
            ax.scatter(g.k, g[col], lw=0, rasterized=True, **POINTS[col])
        ax.set_xscale("symlog", linthresh=1, linscale=0.4)
        ax.set_yscale("log")
        ax.set_xlim(-0.25, answers)
        ax.set_ylim(*reads)
        decades = range(1, int(np.log10(answers)) + 1, 2)
        ax.set_xticks([0, *(10 ** d for d in decades)])
        ax.set_xticklabels(["0", *(f"$10^{d}$" for d in decades)])
        ax.xaxis.set_minor_locator(matplotlib.ticker.FixedLocator(
            [m * 10 ** d for d in range(int(np.log10(answers)) + 1) for m in range(1, 10)
             if m * 10 ** d <= answers]))
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=6))
        ax.set_xlabel("answers $k$", labelpad=1)
        ax.set_ylabel("node reads", labelpad=1)
        ax.tick_params(pad=2)
        ax.grid(True, which="major", lw=0.3, alpha=0.5)
        if title:
            ax.text(0.95, 0.05, title, ha="right", va="bottom", transform=ax.transAxes,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1.0))
        fig.savefig(path, dpi=300)
        plt.close(fig)


def _spearman(a, b):
    return pd.Series(np.asarray(a)).rank().corr(pd.Series(np.asarray(b)).rank())


def sweep_stats(df):
    """Per dataset and curve, the numbers that Section 6.2.4 cites for the swept queries: ranges of
    k and A, Spearman's rho of U_pi(Q;H) and of k with A in each sweep direction, the slack U_H/A from
    1,000 answers on, the queries without answers, and RSR: its range, its slack RSR/A, and the
    largest U_H/RSR."""
    rows = []
    for (name, curve), g in df[(df.workload == "sweep") & (df.B == DEFAULT["B"])].groupby(["dataset", "curve"]):
        slack, many, none = g.U_H / g.A, g[g.k >= 1000], g[g.k == 0]
        rows.append({
            "dataset": name, "curve": curve, "queries": len(g), "below": int((g.U_H < g.A).sum()),
            "k": f"{g.k.min()}-{g.k.max()}", "A": f"{g.A.min()}-{g.A.max()}",
            "rho_UH_A": "/".join(f"{_spearman(d.U_H, d.A):.4f}" for _, d in g.groupby("axis")),
            "rho_k_A": "/".join(f"{_spearman(d.k, d.A):.4f}" for _, d in g.groupby("axis")),
            "slack_k1000_mean": (many.U_H / many.A).mean(), "slack_k1000_max": (many.U_H / many.A).max(),
            "slack_max": slack.max(), "k0": len(none),
            "k0_A": f"{none.A.min()}-{none.A.max()}" if len(none) else "",
            "k0_UH": f"{none.U_H.min()}-{none.U_H.max()}" if len(none) else "",
            "RSR": f"{g.RSR.min()}-{g.RSR.max()}", "RSR_below": int((g.RSR < g.A).sum()),
            "RSR_A": f"{(g.RSR / g.A).min():.2f}-{(g.RSR / g.A).max():.0f}",
            "UH_RSR_max": (g.U_H / g.RSR).max()})
    with pd.option_context("display.width", 300, "display.max_columns", 24, "display.precision", 4):
        print(pd.DataFrame(rows).to_string(index=False))


def rsr_counts(df, label):
    """Over all searches of a run, the RSR comparison of Section 6.2.4: how often RSR falls below A
    and how often each of our bounds exceeds RSR (largest ratio, fanouts), and mean RSR/A per
    dataset and curve at the default fanout."""
    parts = [f"{label}: {len(df)} searches, RSR<A {int((df.RSR < df.A).sum())}"]
    for col in ("U_k", "U_H", "allpos"):
        over = df[df[col] > df.RSR]
        parts.append(f"{col}>RSR {len(over)}" + (
            f" (max {(over[col] / over.RSR).max():.4f}, B {sorted(int(b) for b in over.B.unique())})"
            if len(over) else ""))
    mean = df[df.B == DEFAULT["B"]].groupby(["dataset", "curve"]).apply(lambda g: (g.RSR / g.A).mean())
    parts.append(f"mean RSR/A at B={DEFAULT['B']}: " + ", ".join(
        f"{name} {curve} {value:.1f}" for (name, curve), value in mean.items()))
    print("; ".join(parts))


def read_limits(values, from_decade=False):
    """Shared node-read limits of a row; RSR is the top series, so its dotted line gets room
    to clear the frame of the narrow margin plots. from_decade starts the axis at the decade at or
    below the fewest reads (10^0 when a query reads only the root), so that it starts at a tick."""
    low = 10.0 ** np.floor(np.log10(values.min())) if from_decade else values.min() / 1.5
    return low, values.max() * 3


def k_row(specs, out_dir, paper_suffix=None, legend_points=True):
    """One k panel per TAG:DATASET:CURVE with shared axes, plus the legend strip (legend_points
    as points in _legend_handles)."""
    runs = []
    for spec in specs:
        tag, name, curve = spec.split(":")
        _, df = load(tag)
        sweep_stats(df[df.dataset == name])
        rsr_counts(df[df.dataset == name], tag)
        runs.append((name, curve, pd.concat(_sweep_rows(df, name, curve))))
    values = pd.concat([g[list(FIGURE_LINES)] for _, _, g in runs]).to_numpy()
    reads = read_limits(values)
    answers = max(g.k.max() for _, _, g in runs) * 1.5
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for name, curve, g in runs:
        path = out_dir / f"eval_rs_sweep_{name}_{curve}.pdf"
        k_panel(g, path, reads, answers, title=NAMES.get(name, name))
        made.append((name, path))
    legend = out_dir / "eval_rs_sweep_legend.pdf"
    legend_strip(runs[0][2].columns, legend, points=legend_points)
    if paper_suffix is not None:
        for name, path in made:
            shutil.copy(path, PAPER_FIGS / f"eval_rs_sweep_{name}{paper_suffix}.pdf")
        shutil.copy(legend, PAPER_FIGS / f"eval_rs_sweep_legend{paper_suffix}.pdf")
    print("figures:", *[p.name for _, p in made], legend.name, "| node-read limits", np.round(reads, 2),
          "| k up to", int(answers))


def sweep_row(specs, out_dir, paper_suffix=None, space="rank"):
    """One sweep panel per TAG:DATASET:CURVE with shared node-read limits, plus the legend strip."""
    assert len(specs) in PANELS, f"a row holds {' or '.join(map(str, PANELS))} panels"
    runs = []
    for spec in specs:
        tag, name, curve = spec.split(":")
        summary, df = load(tag)
        runs.append((summary["n"], df, name, curve))
    values = pd.concat([pd.concat(_sweep_rows(df, name, curve))[list(FIGURE_LINES)]
                        for _, df, name, curve in runs]).to_numpy()
    reads = read_limits(values, from_decade=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    made = []
    for n, df, name, curve in runs:
        path = out_dir / f"eval_rs_sweep_{name}_{curve}.pdf"
        sweep_figure(df, name, curve, n, path, panel=PANELS[len(specs)], reads=reads, space=space,
                     title=NAMES.get(name, name))
        made.append((name, path))
    legend = out_dir / "eval_rs_sweep_legend.pdf"
    legend_strip(runs[0][1].columns, legend)
    if paper_suffix is not None:
        for name, path in made:
            shutil.copy(path, PAPER_FIGS / f"eval_rs_sweep_{name}{paper_suffix}.pdf")
        shutil.copy(legend, PAPER_FIGS / f"eval_rs_sweep_legend{paper_suffix}.pdf")
    print("figures:", *[p.name for _, p in made], legend.name, "| node-read limits", np.round(reads, 2))


def sensitivity_figure(df, name, curve, path):
    """Mean reads and bounds over grid positions as one variable of the bound changes."""
    g = df[(df.dataset == name) & (df.curve == curve) & (df.workload == "grid")]
    fanout, area, aspect = DEFAULT["B"], DEFAULT["area"], DEFAULT["aspect"]
    cols = list(FIGURE_LINES)
    panels = [
        ("query area (fraction of $n^2$)", g[(g.B == fanout) & (g.aspect == aspect)].groupby("area")[cols].mean(), None),
        ("aspect ratio", g[(g.B == fanout) & (g.area == area)].groupby("aspect")[cols].mean(), [1, 4, 16]),
        ("fanout $B$", g[(g.area == area) & (g.aspect == aspect)].groupby("B")[cols].mean(), [4, 16, 64, 256]),
    ]
    base = g[(g.B == fanout) & (g.area == area) & (g.aspect == aspect)]
    hist = sorted(int(c[5:]) for c in g.columns if c.startswith("U_H_h") and base[c].notna().any())
    by_h = pd.DataFrame({"A": base.A.mean(),
                         "U_H": [base[f"U_H_h{h}"].mean() for h in hist], "RSR": base.RSR.mean()}, index=hist)
    panels.append(("histogram bits $\\ell$", by_h, hist))
    with plt.rc_context(plot_style()):
        fig, axes = plt.subplots(2, 2, figsize=(3.33, 2.55))
        for i, (ax, (label, table, ticks)) in enumerate(zip(axes.ravel(), panels)):
            for col, _, style in LINES:
                if col in table:
                    ax.plot(table.index, table[col], marker="o", ms=1.8, **style)
            ax.set_yscale("log")
            # Show at least two decade labels instead of minor labels such as 6x10^1.
            low, high = np.log10(ax.get_ylim())
            if np.floor(high) - np.ceil(low) < 1:
                ax.set_ylim(10 ** np.floor(low), 10 ** np.ceil(high))
            ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            if i < 3:
                ax.set_xscale("log")
                # Label every decade; the automatic count shrinks as the tick labels grow.
                ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(numticks=9))
            if ticks is not None:
                ax.set_xticks(ticks)
                ax.set_xticklabels([str(v) for v in ticks])
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlabel(label, labelpad=1)
            ax.grid(True, which="major", lw=0.3, alpha=0.5)
            ax.tick_params(pad=1)
        axes[0, 0].set_ylabel("node reads", labelpad=2)
        axes[1, 0].set_ylabel("node reads", labelpad=2)
        fig.legend(handles=_legend_handles(df.columns, FIGURE_LINES), loc="upper center", ncol=4,
                   frameon=False, handlelength=1.5, handletextpad=0.4, columnspacing=0.9,
                   borderaxespad=0.1)
        fig.subplots_adjust(left=0.12, right=0.98, bottom=0.145, top=0.875, wspace=0.28, hspace=0.55)
        fig.savefig(path)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tag", default="smoke_1m")
    parser.add_argument("--sweep", nargs="*", default=None, help="dataset:curve pairs (default: all)")
    parser.add_argument("--sensitivity", nargs="*", default=None, help="dataset:curve pairs (default: all)")
    parser.add_argument("--paper", nargs="?", const="", default=None, metavar="SUFFIX",
                        help="copy the first sweep/sensitivity figures to paper/figs/eval_rs_{kind}SUFFIX.pdf")
    parser.add_argument("--row", nargs="+", default=None, metavar="TAG:DATASET:CURVE",
                        help="only draw one k panel per run for a row across the page, and the legend")
    parser.add_argument("--maps", action="store_true",
                        help="with --row, draw the earlier map panels with marginal sweep plots instead")
    parser.add_argument("--both", action="store_true",
                        help="with --row, draw the k panels and the map panels, with one legend for both")
    parser.add_argument("--space", choices=("rank", "data"), default="rank",
                        help="draw the map panels in rank space or in the records' coordinates")
    args = parser.parse_args()

    if args.row and args.both:
        k_row(args.row, OUT / "sweep_row", args.paper, legend_points="both")
        maps = OUT / "sweep_row_maps"
        sweep_row(args.row, maps)
        if args.paper is not None:
            for spec in args.row:
                _, name, curve = spec.split(":")
                shutil.copy(maps / f"eval_rs_sweep_{name}_{curve}.pdf",
                            PAPER_FIGS / f"eval_rs_sweep_{name}_maps{args.paper}.pdf")
        return
    if args.row and not args.maps:
        k_row(args.row, OUT / "sweep_row", args.paper)
        return
    if args.row:
        sweep_row(args.row, OUT / ("sweep_row_maps" if args.space == "rank" else "sweep_row_data"),
                  args.paper, args.space)
        return
    summary, df = load(args.tag)
    out_dir = OUT / args.tag
    figs = out_dir / "figs"
    figs.mkdir(parents=True, exist_ok=True)
    table = summarize(summary, df)
    table.to_csv(out_dir / "table_rs.csv", index=False)
    io, tight, paper = latex_tables(table)
    (out_dir / "table_rs_io.tex").write_text(io)
    (out_dir / "table_rs_tight.tex").write_text(tight)
    (out_dir / "table_rs_paper.tex").write_text(paper)
    cols = ["k", "A", "A_leaf", "U_k", "U_K", "U_H", "allpos", "RSR"]
    by_area = (df[(df.workload == "grid") & (df.B == DEFAULT["B"]) & (df.aspect == 1)]
               .groupby(["dataset", "curve", "area"])[cols].mean())
    by_area.to_csv(out_dir / "by_area.csv")
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.precision", 3):
        print(table.to_string(index=False))
        print(by_area.round(1).to_string())
    sweep_stats(df)
    rsr_counts(df, args.tag)

    pairs = [(d, c) for d in summary["datasets"] for c in summary["curves"]]
    parse = lambda items: pairs if items is None else [tuple(s.split(":")) for s in items]
    made = {"sweep": [], "sensitivity": []}
    for name, curve in parse(args.sweep):
        path = figs / f"eval_rs_sweep_{name}_{curve}{'' if args.space == 'rank' else '_data'}.pdf"
        sweep_figure(df, name, curve, summary["n"], path, space=args.space)
        made["sweep"].append(path)
    for name, curve in parse(args.sensitivity):
        path = figs / f"eval_rs_sensitivity_{name}_{curve}.pdf"
        sensitivity_figure(df, name, curve, path)
        made["sensitivity"].append(path)
    if args.paper is not None:
        for kind, paths in made.items():
            if paths:
                shutil.copy(paths[0], PAPER_FIGS / f"eval_rs_{kind}{args.paper}.pdf")
    print("figures:", *[p.name for ps in made.values() for p in ps])


if __name__ == "__main__":
    main()
