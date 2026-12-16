#!/usr/bin/env python3
"""Generate aligned, zero-overlap PVLDB Section 6 figures from synced Windows exp_results/*.json.

Produces (in artifacts/eval-devbox-figs/ as both vector .pdf and 240-dpi .png for visual verification,
and copies vector PDFs to paper/figs/ when --paper is passed):
  1. eval_cost_speed.pdf       -- Fig. 7  (§6.2.1): C O(p) local-cost latency vs. run enum & Moore [30] (p=8..32 & d=2..6)
  2. eval_rs_mechanisms.pdf    -- Fig. 10 (§6.2.2): R-tree cert ablation, 10M SLA admit (+H-Unif) & p=8..36 empty-cell scaling
  3. eval_pq_multicol.pdf      -- Fig. 11 (§6.3):   14M NYC & 60M SF10 cold wide scans, cost hierarchy rho & regret vs. time
  4. eval_engines_bytecut.pdf  -- Fig. 12 (§6.4):   10M Hudi/Iceberg/Delta byte-cut layouts, Hudi rho & Cold DuckDB + Spark SQL
  5. eval_scale_dynamic.pdf    -- Fig. 13 (§6.5):   NYC 1M->168M & SF1->100 crossover + D1 streaming compaction & D2 doubling
  6. eval_hudi_multidim.pdf    -- Fig. 14 (§6.5):   Hudi Q1-Q6 archetypes (V_union), 4-phase shift, d=1..4 dilution & d=3..6 states

Design invariants:
  - Fixed natural PVLDB column width W = 3.35 in (241.2 pt = acmart sigconf \\columnwidth) WITHOUT tight-crop distortion,
    so fonts render at true 1:1 9pt/8pt/7pt and side-by-side figures share identical heights & panel row coordinates.
  - ZERO legends inside any plot axes box: every legend sits in a dedicated frameless top/mid band outside the axes frames,
    verified programmatically via renderer bounding-box checks.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import LogLocator, MaxNLocator, NullFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.paper_fonts import BODY_PT, NOTE_PT, PLOT_SIZES, rc as paper_rc

EXP_DIR = ROOT / "exp_results"
OUT_DIR = ROOT / "artifacts" / "eval-devbox-figs"
PAPER_FIGS = ROOT / "paper" / "figs"
DOCS_ASSETS = ROOT / "docs" / "assets"

# PVLDB exact single-column canvas geometry (241.2 pt width = 3.35 in)
COL_W = 3.35
PAIR_H = 2.04  # Balanced 2x2 height keeping ACKNOWLEDGMENTS comfortably inside Page 12 on Overleaf pdflatex

# Shared row vertical coordinates [y0, y1] in figure fraction across all 2x2 figures (Figs 10-14)
ROW0_Y = (0.605, 0.830)  # Top panels: [0.830..0.996] gives clean air between Row0 headers and top legend
ROW1_Y = (0.128, 0.354)  # Bottom panels: [0.354..0.605] gives clean air for Row0 xticks, mid legends, Row1 headers
MID_LEG_Y = 0.480
TOP_LEG_Y = 0.996

CURVE_COLORS = {
    "INGEST": "#6e6e6e",
    "LINEAR": "#1f77b4",
    "LEX": "#1f77b4",
    "ZORDER": "#ff7f0e",
    "ZC": "#ff7f0e",
    "HILBERT": "#2ca02c",
    "HC": "#2ca02c",
    "LBMC": "#8c564b",
    "RSR": "#c51b7d",
    "VIOL": "#b91c1c",
}
CURVE_MARKERS = {
    "INGEST": "o",
    "LINEAR": "s",
    "LEX": "s",
    "ZORDER": "^",
    "ZC": "^",
    "HILBERT": "D",
    "HC": "D",
}


def _apply_style() -> None:
    plt.rcParams.update({
        **paper_rc(**PLOT_SIZES),
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.35,
        "ytick.minor.width": 0.35,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.minor.size": 1.4,
        "ytick.minor.size": 1.4,
    })


def _make_aligned_2x2(
    left_x0: float = 0.145,
    right_x1: float = 0.985,
    wspace_frac: float = 0.135,
    bottom_span: bool = False,
    fig_h: float = PAIR_H,
    row0_y: Tuple[float, float] = ROW0_Y,
    row1_y: Tuple[float, float] = ROW1_Y,
) -> Tuple[Figure, Tuple[Axes, ...]]:
    """Construct a pixel-aligned 2x2 (or 2-top + 1-wide-bottom) figure on fixed (COL_W, fig_h) canvas."""
    _apply_style()
    fig = plt.figure(figsize=(COL_W, fig_h))
    total_w = right_x1 - left_x0
    col_w = (total_w - wspace_frac) / 2.0
    x_left = left_x0
    x_right = left_x0 + col_w + wspace_frac
    r0_h = row0_y[1] - row0_y[0]
    r1_h = row1_y[1] - row1_y[0]

    ax00 = fig.add_axes([x_left, row0_y[0], col_w, r0_h])
    ax01 = fig.add_axes([x_right, row0_y[0], col_w, r0_h])
    if bottom_span:
        ax1 = fig.add_axes([x_left, row1_y[0], total_w, r1_h])
        return fig, (ax00, ax01, ax1)
    ax10 = fig.add_axes([x_left, row1_y[0], col_w, r1_h])
    ax11 = fig.add_axes([x_right, row1_y[0], col_w, r1_h])
    return fig, (ax00, ax01, ax10, ax11)


def _panel_header(ax: Axes, text: str, pad: float = 2.6) -> None:
    ax.set_title(text, fontsize=BODY_PT - 1.0, fontweight="normal", pad=pad)


def _verify_zero_legend_overlap(fig: Figure, name: str) -> None:
    """Assert zero overlap across legends, x/y tick labels, subplot titles, and text annotations."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w_px, h_px = fig.canvas.get_width_height()
    ax_boxes = [ax.get_window_extent(renderer) for ax in fig.axes]

    for ax in fig.axes:
        if ax.get_legend() is not None:
            raise AssertionError(f"{name}: Axes-internal legend forbidden (place outside axes frame)!")

    for leg in fig.legends:
        lb = leg.get_window_extent(renderer)
        for idx, ab in enumerate(ax_boxes):
            ix0, iy0 = max(lb.x0, ab.x0), max(lb.y0, ab.y0)
            ix1, iy1 = min(lb.x1, ab.x1), min(lb.y1, ab.y1)
            if (ix1 - ix0) > 1.5 and (iy1 - iy0) > 1.5:
                raise AssertionError(
                    f"{name}: Figure legend overlaps subplot {idx} by {(ix1-ix0):.1f}x{(iy1-iy0):.1f} px!"
                )
        for idx, ax in enumerate(fig.axes):
            for artist in [ax.xaxis.label, ax.title, *ax.get_xticklabels()]:
                if not artist.get_visible() or not artist.get_text():
                    continue
                tb = artist.get_window_extent(renderer)
                ix0, iy0 = max(lb.x0, tb.x0), max(lb.y0, tb.y0)
                ix1, iy1 = min(lb.x1, tb.x1), min(lb.y1, tb.y1)
                if (ix1 - ix0) > 1.0 and (iy1 - iy0) > 1.0:
                    raise AssertionError(
                        f"{name}: Legend overlaps text '{artist.get_text()}' on subplot {idx}!"
                    )

    for idx, ax in enumerate(fig.axes):
        # 1. Adjacent x-tick labels must never touch horizontally
        vis_xt = [t for t in ax.get_xticklabels() if t.get_visible() and t.get_text()]
        boxes_xt = [t.get_window_extent(renderer) for t in vis_xt]
        for j in range(len(boxes_xt) - 1):
            if boxes_xt[j].x1 + 2.0 > boxes_xt[j + 1].x0:
                raise AssertionError(
                    f"{name}: Adjacent x-tick labels '{vis_xt[j].get_text()}' and "
                    f"'{vis_xt[j+1].get_text()}' touch/overlap on subplot {idx}!"
                )
        # 2. Adjacent y-tick labels must never touch vertically
        vis_yt = [t for t in ax.get_yticklabels() if t.get_visible() and t.get_text()]
        yt_pairs = sorted([(t.get_window_extent(renderer), t.get_text()) for t in vis_yt], key=lambda p: p[0].y0)
        for j in range(len(yt_pairs) - 1):
            b0, lbl0 = yt_pairs[j]
            b1, lbl1 = yt_pairs[j + 1]
            if b0.y1 - 0.3 > b1.y0:
                raise AssertionError(
                    f"{name}: Adjacent y-tick labels '{lbl0}' and '{lbl1}' overlap vertically "
                    f"on subplot {idx} (gap={b1.y0 - b0.y1:.2f} px)!"
                )
        # 3. Subplot text annotations must never collide with subplot title, y-tick labels, or canvas border
        title_b = ax.title.get_window_extent(renderer) if (ax.title.get_visible() and ax.title.get_text()) else None
        for txt in ax.texts:
            if not txt.get_visible() or not txt.get_text():
                continue
            tb = txt.get_window_extent(renderer)
            if tb.x0 < -1.0 or tb.x1 > w_px + 1.0 or tb.y0 < -1.0 or tb.y1 > h_px + 1.0:
                raise AssertionError(f"{name}: Text '{txt.get_text()}' clipped outside canvas on subplot {idx}!")
            if title_b is not None:
                ix0, iy0 = max(tb.x0, title_b.x0), max(tb.y0, title_b.y0)
                ix1, iy1 = min(tb.x1, title_b.x1), min(tb.y1, title_b.y1)
                if (ix1 - ix0) > 0.5 and (iy1 - iy0) > 0.5:
                    raise AssertionError(
                        f"{name}: Text '{txt.get_text()}' collides with title '{ax.title.get_text()}' on subplot {idx}!"
                    )
            for yb, ylbl in yt_pairs:
                ix0, iy0 = max(tb.x0, yb.x0), max(tb.y0, yb.y0)
                ix1, iy1 = min(tb.x1, yb.x1), min(tb.y1, yb.y1)
                if (ix1 - ix0) > 0.5 and (iy1 - iy0) > 0.5:
                    raise AssertionError(
                        f"{name}: Text '{txt.get_text()}' collides with y-tick '{ylbl}' on subplot {idx}!"
                    )


def _save(fig: Figure, stem: Path, copy_png_to_docs: bool = True) -> Path:
    _verify_zero_legend_overlap(fig, stem.name)
    pdf_path = stem.with_suffix(".pdf")
    png_path = stem.with_suffix(".png")
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=240)
    if copy_png_to_docs and DOCS_ASSETS.exists():
        shutil.copy2(png_path, DOCS_ASSETS / png_path.name)
    plt.close(fig)
    return pdf_path


# ==============================================================================
# 1. Figure 7: Local-Cost Latency vs. Run Enumeration & Moore [30] (2D & d=2..6)
# ==============================================================================
def build_cost_speed(out_dir: Path) -> Path:
    from tools.eval_cost_speed import COLORS, CURVES, MARKERS, METHODS, draw, shown

    cs_doc = json.loads((EXP_DIR / "cost_speed_windows.json").read_text(encoding="utf-8"))
    cd_doc = json.loads((EXP_DIR / "c_cert_and_dims.json").read_text(encoding="utf-8"))
    bits_rows = cs_doc["panel_a_bits_p8_to_p32"]["csv_rows"]
    nd_rows = cd_doc["nd_counter_and_moore"]["rows"]

    _apply_style()
    fig = plt.figure(figsize=(COL_W, 2.08))
    left = fig.add_axes([0.145, 0.185, 0.515, 0.615])
    right = fig.add_axes([0.695, 0.185, 0.290, 0.615], sharey=left)

    style = {
        (m, c): dict(
            color=COLORS[c], linestyle=ls, linewidth=1.15 if m == "ours" else 0.85,
            marker=MARKERS[c], markersize=3.0, markeredgewidth=0.65,
            markerfacecolor=COLORS[c] if m == "ours" else "white",
        )
        for m, _, ls in METHODS for c in CURVES
    }

    b_left = draw(left, shown(bits_rows), "bits", style)
    moore_p16 = next(r["moore_run_stepping_us"] for r in nd_rows if r["d"] == 2 and abs(r["selectivity"] - 1e-4) < 1e-9)
    left.plot([16], [moore_p16], marker="P", markersize=3.8, color="#6a3d9a", linestyle="none", zorder=5)
    left.annotate(
        "Moore", (16, moore_p16), xytext=(-3, 4), textcoords="offset points",
        ha="right", va="bottom", fontsize=NOTE_PT - 0.6, color="#6a3d9a",
    )

    acc_path = EXP_DIR / "accept_upgrades.json"
    dp_rows = []
    if acc_path.exists():
        acc_doc = json.loads(acc_path.read_text(encoding="utf-8"))
        dp_rows = acc_doc.get("generic_2d_state_dp_vs_alg1", {}).get("rows", [])
    if dp_rows:
        dp_xs = [int(r["bits"]) for r in dp_rows]
        dp_ys = [float(r.get("lean_2d_array_dp_us", r["generic_2d_state_dp_us"])) for r in dp_rows]
        left.plot(
            dp_xs, dp_ys, color="#7b3294", linestyle=":", linewidth=1.0,
            marker="s", markersize=2.6, markerfacecolor="white", markeredgewidth=0.65, zorder=4,
        )

    dims_sel = [r for r in nd_rows if abs(r["selectivity"] - 1e-4) < 1e-9]
    ds = [r["d"] for r in dims_sel]
    hc_ours = [r["ours_HC_us"] for r in dims_sel]
    zc_ours = [r["ours_ZC_us"] for r in dims_sel]
    right.plot(ds, hc_ours, **style[("ours", "HC")], zorder=4)
    right.plot(ds, zc_ours, **style[("ours", "ZC")], zorder=4)

    enum_d_hc = [(r["d"], r["lawder_king_enum_HC_us"]) for r in dims_sel if r["lawder_king_enum_HC_us"] is not None]
    enum_d_zc = [(r["d"], r["lawder_king_enum_ZC_us"]) for r in dims_sel if r["lawder_king_enum_ZC_us"] is not None]
    d4_cube = {
        "enumeration_" + r["curve"]: float(r["enumeration_us"])
        for r in cs_doc["panel_b_dims_d2_to_d4_p16"]["csv_rows"]
        if int(r["dims"]) == 4
    }
    enum_hc_pts = sorted([(d, v) for d, v in enum_d_hc if d <= 3] + [(4, d4_cube["enumeration_HC"])])
    enum_zc_pts = sorted([(d, v) for d, v in enum_d_zc if d <= 3] + [(4, d4_cube["enumeration_ZC"])])
    right.plot([p[0] for p in enum_hc_pts], [p[1] for p in enum_hc_pts], **style[("enumeration", "HC")], zorder=3)
    right.plot([p[0] for p in enum_zc_pts], [p[1] for p in enum_zc_pts], **style[("enumeration", "ZC")], zorder=3)
    right.annotate(
        "enum.\n>1 s", xy=(4.15, d4_cube["enumeration_HC"]), xytext=(5.0, 1.8e6),
        fontsize=NOTE_PT - 0.7, color="#555555", ha="center", va="bottom",
        arrowprops=dict(arrowstyle="->", lw=0.45, color="#777777"),
    )
    right.text(5.95, hc_ours[-1] * 1.55, "38×", ha="right", va="bottom", fontsize=NOTE_PT - 0.5, color=COLORS["HC"])

    lowest = min(b_left[0], min(hc_ours), min(zc_ours))
    highest = max(b_left[1], d4_cube["enumeration_HC"])
    left.set_yscale("log")
    left.yaxis.set_major_locator(LogLocator(numticks=9))
    left.set_ylim(10 ** np.floor(np.log10(lowest)), 3.2 * (10 ** np.ceil(np.log10(highest))))
    left.yaxis.set_minor_formatter(NullFormatter())
    plt.setp(right.get_yticklabels(), visible=False)

    left.set_xlim(6.6, 37.8)
    right.set_xticks([2, 3, 4, 5, 6])
    right.set_xlim(1.55, 6.45)

    left.set_xlabel("(a) grid precision $p$ ($d{=}2$)", labelpad=1.5)
    right.set_xlabel("(b) dimensions $d$", labelpad=1.5)
    left.set_ylabel("time per query ($\\mu$s)", labelpad=1.5)

    for ax in (left, right):
        ax.grid(True, which="major", axis="y", linewidth=0.3, alpha=0.38)
        ax.tick_params(pad=1.2)

    handles = [
        Line2D([], [], label="HC, Alg. 1", **style[("ours", "HC")]),
        Line2D([], [], label="HC, enum.", **style[("enumeration", "HC")]),
        Line2D([], [], label="ZC, LBMC", **style[("ours", "ZC")]),
        Line2D([], [], label="ZC, enum.", **style[("enumeration", "ZC")]),
        Line2D([], [], marker="P", color="#6a3d9a", linestyle="none", markersize=3.8, label="Moore step"),
    ]
    if dp_rows:
        handles.insert(
            2,
            Line2D([], [], color="#7b3294", linestyle=":", linewidth=1.0, marker="s",
                   markersize=2.6, markerfacecolor="white", markeredgewidth=0.65, label="HC, 2D array-DP"),
        )
    fig.legend(
        handles=handles, ncol=3, loc="upper center", bbox_to_anchor=(0.54, 0.995),
        frameon=False, handlelength=1.65, columnspacing=0.72, handletextpad=0.30,
        labelspacing=0.18, fontsize=BODY_PT - 1.35,
    )
    return _save(fig, out_dir / "eval_cost_speed")


# ==============================================================================
# 2. Figure 10: R-Tree Mechanisms (Ablation, 10M SLA + H-Unif, p=8..36 Lemma 8)
# ==============================================================================
def build_rs_mechanisms(out_dir: Path) -> Path:
    rt_doc = json.loads((EXP_DIR / "rtree_supplement.json").read_text(encoding="utf-8"))
    # Match eval_rs_sensitivity.pdf height (2.54 in) on Page 10 for exact side-by-side symmetry
    fig, (ax_ab, ax_sl, ax_em) = _make_aligned_2x2(
        left_x0=0.145, right_x1=0.985, wspace_frac=0.145, bottom_span=True, fig_h=2.54
    )

    top_handles = [
        Patch(facecolor=CURVE_COLORS["HC"], label="HC"),
        Patch(facecolor=CURVE_COLORS["ZC"], label="ZC"),
        Patch(facecolor="#aaaaaa", hatch="///", alpha=0.55, edgecolor="#444444", linewidth=0.4, label="violates $A$ (*non-cert.)"),
    ]
    fig.legend(
        handles=top_handles, ncol=3, loc="upper center", bbox_to_anchor=(0.54, TOP_LEG_Y),
        frameon=False, borderpad=0.05, borderaxespad=0.0, columnspacing=0.9, handlelength=1.1, handletextpad=0.35, fontsize=BODY_PT - 1.2,
    )

    ind_json_p = EXP_DIR / "india_rtree.json"
    if ind_json_p.exists():
        ab_labels = ["Cuts", "+Loc", "+$\\mathcal{H}$", "+Pos"]
        ind_ab = json.loads(ind_json_p.read_text(encoding="utf-8"))["certificate_ablation_10m_ind"]
        hc_ab = [
            float(ind_ab["HC"]["full_cuts_only"]),
            float(ind_ab["HC"]["plus_runs_ext_U_K"]),
            float(ind_ab["HC"]["plus_per_scale_H"]),
            float(ind_ab["HC"]["plus_pos_cap_U_H"]),
        ]
        zc_ab = [
            float(ind_ab["ZC"]["full_cuts_only"]),
            float(ind_ab["ZC"]["plus_runs_ext_U_K"]),
            float(ind_ab["ZC"]["plus_per_scale_H"]),
            float(ind_ab["ZC"]["plus_pos_cap_U_H"]),
        ]
        use_log_ab = True
    else:
        ab_labels = ["$K$", "Full", "+Loc", "+Pos"]
        ab_src = rt_doc["certificate_ablation_10m_us"]
        hc_ab = [float(v) for v in ab_src["HC_mean_slack"]]
        zc_ab = [float(v) for v in ab_src["ZC_mean_slack"]]
        use_log_ab = False
    xa = np.arange(len(ab_labels))
    wa = 0.36
    ax_ab.bar(xa - wa / 2, hc_ab, width=wa, color=CURVE_COLORS["HC"], zorder=3)
    ax_ab.bar(xa + wa / 2, zc_ab, width=wa, color=CURVE_COLORS["ZC"], zorder=3)
    top_pos = max(hc_ab[3], zc_ab[3])
    if use_log_ab:
        ax_ab.set_yscale("log")
        ax_ab.set_ylim(1.0, 420.0)
        ax_ab.yaxis.set_major_locator(LogLocator(base=10.0, numticks=4))
        ax_ab.yaxis.set_minor_formatter(NullFormatter())
        ax_ab.text(xa[3], top_pos * 1.32, f"{top_pos:.1f}×", ha="center", va="bottom", fontsize=NOTE_PT - 0.3, fontweight="bold")
    else:
        ax_ab.set_ylim(0, max(31.5, max(max(hc_ab), max(zc_ab)) * 1.16))
        ax_ab.text(xa[3], top_pos + 1.4, f"{top_pos:.1f}×", ha="center", va="bottom", fontsize=NOTE_PT - 0.3, fontweight="bold")
    ax_ab.set_xticks(xa)
    ax_ab.set_xticklabels(ab_labels, fontsize=BODY_PT - 1.3)
    ax_ab.set_ylabel("slack $U/A$", labelpad=1.5)
    _panel_header(ax_ab, "(a) Cert. ablation (10M)")
    ax_ab.grid(True, axis="y", lw=0.3, alpha=0.38, zorder=0)
    ax_ab.tick_params(pad=1.2)

    sla_hc = rt_doc["sla_and_baselines"]["HC"]
    sla_zc = rt_doc["sla_and_baselines"]["ZC"]
    m_specs = [
        ("RSR_bound", "RSR", True),
        ("TS96_density", "TS*", False),
        ("H_Local_Uniform", "$\\mathcal{H}$U*", False),
        ("U_hist_cert", "$U_{\\mathcal{H}}$", True),
        ("BlockBox_V_ell", "$V_{10}$", True),
    ]
    xs_s = np.arange(len(m_specs))
    ws = 0.36
    rec_hc = [sla_hc[k]["sla_safe_recall_pct"] for k, _, _ in m_specs]
    rec_zc = [sla_zc[k]["sla_safe_recall_pct"] for k, _, _ in m_specs]
    bh = ax_sl.bar(xs_s - ws / 2, rec_hc, width=ws, color=CURVE_COLORS["HC"], zorder=3)
    bz = ax_sl.bar(xs_s + ws / 2, rec_zc, width=ws, color=CURVE_COLORS["ZC"], zorder=3)
    for idx, (_, _, valid) in enumerate(m_specs):
        if not valid:
            for b in (bh[idx], bz[idx]):
                b.set_hatch("///")
                b.set_alpha(0.45)
                b.set_edgecolor("#444444")
                b.set_linewidth(0.35)
    ax_sl.text(0, 2.5, "0%", ha="center", va="bottom", fontsize=NOTE_PT - 0.5, color="#555555")
    ax_sl.text(1, 97.0, "44%", ha="center", va="bottom", fontsize=NOTE_PT - 0.8, color=CURVE_COLORS["VIOL"])
    ax_sl.text(2, 102.0, "69%", ha="center", va="bottom", fontsize=NOTE_PT - 0.8, color=CURVE_COLORS["VIOL"])
    ax_sl.set_xticks(xs_s)
    ax_sl.set_xticklabels([lbl for _, lbl, _ in m_specs], fontsize=BODY_PT - 1.5)
    ax_sl.set_ylim(0, 126)
    ax_sl.set_yticks([0, 50, 100])
    ax_sl.set_ylabel("SLA recall (%)", labelpad=1.0)
    _panel_header(ax_sl, "(b) 10M SLA admit")
    ax_sl.grid(True, axis="y", lw=0.3, alpha=0.38, zorder=0)
    ax_sl.tick_params(pad=1.2)

    emp = rt_doc["empty_query_multi_fanout"]
    p_vals = sorted({int(r["p"]) for r in emp})
    fanout_styles = [
        (4, "-", 1.15),
        (16, "--", 0.85),
        (64, "-.", 0.80),
        (102, (0, (4, 1.5)), 1.00),
        (256, ":", 0.90),
    ]
    for curve_k in ("ZC", "HC"):
        for fan_b, ls_b, lw_b in fanout_styles:
            ys_e = [
                next(r["reads_per_log_B_n"] for r in emp if r["curve"] == curve_k and r["fanout"] == fan_b and r["p"] == pv)
                for pv in p_vals
            ]
            ax_em.plot(
                p_vals, ys_e, color=CURVE_COLORS[curve_k], linestyle=ls_b, linewidth=lw_b,
                marker=(CURVE_MARKERS[curve_k] if fan_b in (4, 102) else None),
                markersize=2.5, zorder=3,
            )

    ax_em.set_xticks(p_vals)
    ax_em.set_xlim(7.0, 37.0)
    ax_em.set_ylim(0, 32.5)
    ax_em.set_yticks([0, 10, 20, 30])
    ax_em.set_xlabel("grid precision $p$ ($n=2^p$ up to $6.87\\times10^{10}$, empty $1{\\times}1$ cell)", labelpad=1.2)
    ax_em.set_ylabel("$A / \\log_B n$", labelpad=1.5)
    _panel_header(ax_em, "(c) Lemma 8 scaling across fanouts $B$", pad=2.0)
    ax_em.grid(True, lw=0.3, alpha=0.38, zorder=0)
    ax_em.tick_params(pad=1.2)

    fan_handles = [
        Line2D([], [], color="#444444", linestyle=ls_b, linewidth=lw_b,
               marker=("o" if fan_b in (4, 102) else None), markersize=2.3, label=f"$B{{=}}{fan_b}$")
        for fan_b, ls_b, lw_b in fanout_styles
    ]
    fig.legend(
        handles=fan_handles, ncol=5, loc="center", bbox_to_anchor=(0.56, MID_LEG_Y),
        frameon=False, borderpad=0.1, columnspacing=0.65, handlelength=1.45, handletextpad=0.25, fontsize=NOTE_PT - 0.1,
    )

    return _save(fig, out_dir / "eval_rs_mechanisms")


# ==============================================================================
# 3. Figure 11: Multi-Column Parquet Selection, Cold I/O & Regret vs. Time
# ==============================================================================
def build_parquet_multicol(out_dir: Path) -> Path:
    pq_doc = json.loads((EXP_DIR / "parquet_multicol.json").read_text(encoding="utf-8"))
    # Match build_engines_bytecut height (2.26 in) so Figs 11 & 12 + Table 6 fit cleanly on Page 11
    fig, (ax_nyc, ax_tpc, ax_corr, ax_tm) = _make_aligned_2x2(
        left_x0=0.145, right_x1=0.985, wspace_frac=0.155, fig_h=2.26
    )

    top_handles = [
        Patch(facecolor=CURVE_COLORS["LINEAR"], label="LINEAR"),
        Patch(facecolor=CURVE_COLORS["ZORDER"], label="ZORDER"),
        Patch(facecolor=CURVE_COLORS["HILBERT"], label="HILBERT"),
        Line2D([], [], marker="*", color="black", linestyle="none", markersize=4.8, label="Score$_{10}$ (0% reg.)"),
    ]
    fig.legend(
        handles=top_handles, ncol=4, loc="upper center", bbox_to_anchor=(0.54, TOP_LEG_Y),
        frameon=False, borderpad=0.05, borderaxespad=0.0, columnspacing=0.65, handlelength=1.0, handletextpad=0.28, fontsize=BODY_PT - 1.3,
    )

    ds_specs = [
        (ax_nyc, "nyc", "(a) NYC (14M, cold)", [("pickup_lonlat", "Pick"), ("dropoff_lonlat", "Drop"), ("dist_fare", "Dist")], 292.0),
        (ax_tpc, "tpch", "(b) SF10 (60M, cold)", [("ship_receipt", "Ship"), ("commit_supp", "Com"), ("order_part", "Ord")], 865.0),
    ]
    curves = ("LINEAR", "ZORDER", "HILBERT")
    offsets = (-0.25, 0.0, 0.25)

    for col_i, (ax, ds_key, ds_title, pair_labels, y_max) in enumerate(ds_specs):
        rep = pq_doc["datasets"][ds_key]
        layouts = rep["layouts"]
        picked = rep["selectors"]["Score_10"]["pick"]
        sql_spd = rep["selectors"]["Score_10"]["picked_sql_speedup_vs_ingest"]
        ing_gb = layouts["INGEST"]["hold_wide_mb"] / 1e3

        x_base = np.arange(len(pair_labels))
        for c_idx, c_name in enumerate(curves):
            vals_gb = [layouts[f"{p_key}:{c_name}"]["hold_wide_mb"] / 1e3 for p_key, _ in pair_labels]
            bars = ax.bar(
                x_base + offsets[c_idx], vals_gb, width=0.23,
                color=CURVE_COLORS[c_name], edgecolor="none", zorder=3,
            )
            for p_idx, (p_key, _) in enumerate(pair_labels):
                if f"{p_key}:{c_name}" == picked:
                    b = bars[p_idx]
                    bx = b.get_x() + b.get_width() / 2
                    by = b.get_height()
                    ax.plot(bx, by + 0.065 * y_max, marker="*", markersize=4.8, color="black", zorder=5)
                    ax.text(
                        bx + (0.28 if ds_key == "tpch" else -0.22),
                        by + 0.135 * y_max,
                        f"{sql_spd:.1f}× SQL",
                        ha="center", va="bottom", fontsize=NOTE_PT - 0.5, fontweight="bold",
                    )

        ax.axhline(ing_gb, color=CURVE_COLORS["INGEST"], ls="--", lw=0.75, zorder=2)
        ax.text(
            0.03, ing_gb + 0.025 * y_max, f"INGEST {ing_gb:.0f} GB",
            transform=ax.get_yaxis_transform(), fontsize=NOTE_PT - 0.5, color="#444444", ha="left", va="bottom",
        )
        ax.set_xticks(x_base)
        ax.set_xticklabels([lbl for _, lbl in pair_labels], fontsize=BODY_PT - 1.2)
        ax.set_ylim(0, y_max)
        _panel_header(ax, ds_title)
        if col_i == 0:
            ax.set_ylabel("wide scan (GB)", labelpad=1.2)
        ax.grid(True, axis="y", lw=0.3, alpha=0.38, zorder=0)
        ax.tick_params(pad=1.2)

    stages = ["RG $C_L$", "$C_L$", "$U_t$", "$V_{10}$"]
    nyc_hc = pq_doc["datasets"]["nyc"]["sfc_cost_correlations"]["per_query_on_primary_layouts"]["pickup_lonlat:HILBERT"]
    tpc_hc = pq_doc["datasets"]["tpch"]["sfc_cost_correlations"]["per_query_on_primary_layouts"]["ship_receipt:HILBERT"]
    m_keys = ["RG_Scale_SFC_CL", "Fine_SFC_CL", "Cert_U_t", "BlockBox_V_10"]
    rho_nyc = [nyc_hc[k]["primary_2d_vs_wide_mb"]["spearman_rho"] for k in m_keys]
    rho_tpc = [tpc_hc[k]["primary_2d_vs_wide_mb"]["spearman_rho"] for k in m_keys]
    xs_c = np.arange(len(stages))
    ax_corr.plot(xs_c, rho_nyc, color=CURVE_COLORS["HILBERT"], marker="D", ms=3.0, lw=1.05)
    ax_corr.plot(xs_c, rho_tpc, color=CURVE_COLORS["LINEAR"], marker="s", ms=2.9, lw=1.05, ls="--")
    ax_corr.text(2.96, 1.03, "1.00", ha="right", va="bottom", fontsize=NOTE_PT - 0.65, fontweight="bold")
    ax_corr.set_xlim(-0.32, 3.32)
    ax_corr.set_xticks(xs_c)
    ax_corr.set_xticklabels(stages, fontsize=BODY_PT - 1.4)
    ax_corr.set_ylim(0.12, 1.26)
    ax_corr.set_yticks([0.2, 0.6, 1.0])
    ax_corr.set_ylabel("Spearman $\\rho$", labelpad=1.2)
    _panel_header(ax_corr, "(c) Cost vs. scan MB", pad=2.0)
    ax_corr.grid(True, axis="y", lw=0.3, alpha=0.38, zorder=0)
    ax_corr.tick_params(pad=1.2)

    corr_handles = [
        Line2D([], [], color=CURVE_COLORS["HILBERT"], marker="D", ms=2.8, lw=1.0, label="NYC"),
        Line2D([], [], color=CURVE_COLORS["LINEAR"], marker="s", ms=2.7, lw=1.0, ls="--", label="SF10"),
    ]
    fig.legend(
        handles=corr_handles, ncol=2, loc="center", bbox_to_anchor=(0.315, MID_LEG_Y),
        frameon=False, borderpad=0.1, columnspacing=0.7, handlelength=1.4, handletextpad=0.3, fontsize=NOTE_PT - 0.1,
    )

    sel_points = [
        ("SampleSort_0.25pct", "SS-0.25%", "#9e9e9e", "P"),
        ("SampleSort_1pct", "SS-1%", "#7f7f7f", "o"),
        ("Score_8", "Sc.$_8$", CURVE_COLORS["LINEAR"], "^"),
        ("Score_10", "Sc.$_{10}$", CURVE_COLORS["HILBERT"], "D"),
        ("SampleSort_5pct", "SS-5%", "#444444", "s"),
        ("Cert_U_t", "$U_t$", CURVE_COLORS["ZORDER"], "v"),
        ("Crossings_X", "$C_L/X$", CURVE_COLORS["VIOL"], "X"),
    ]
    for sk, slbl, scol, smk in sel_points:
        s_nyc = pq_doc["datasets"]["nyc"]["selectors"][sk]
        s_tpc = pq_doc["datasets"]["tpch"]["selectors"][sk]
        t_mean = 0.5 * (
            s_nyc.get("time_ms", s_nyc.get("time_ms_median"))
            + s_tpc.get("time_ms", s_tpc.get("time_ms_median"))
        ) / 1e3
        reg_max = max(
            s_nyc.get("excess_wide_bytes_pct", s_nyc.get("max_excess_wide_bytes_pct", 0.0)),
            s_tpc.get("excess_wide_bytes_pct", s_tpc.get("max_excess_wide_bytes_pct", 0.0)),
        )
        ax_tm.scatter([max(0.014, t_mean)], [reg_max], color=scol, marker=smk, s=15, zorder=4)
        if slbl == "$U_t$":
            ax_tm.annotate(slbl, (t_mean, reg_max), xytext=(-4, 2), textcoords="offset points",
                           ha="right", va="bottom", fontsize=NOTE_PT - 0.4, color=scol, fontweight="bold")
        elif slbl == "$C_L/X$":
            ax_tm.annotate(slbl, (max(0.014, t_mean), reg_max), xytext=(4, -2), textcoords="offset points",
                           ha="left", va="center", fontsize=NOTE_PT - 0.4, color=scol, fontweight="bold")

    ax_tm.annotate(
        "Sc.$_{8,10}$, SS (0%)",
        xy=(4.2, 0.0), xytext=(0.35, 3.8),
        fontsize=NOTE_PT - 0.6, fontweight="bold", color="#1b5e20", ha="center", va="bottom",
        arrowprops=dict(arrowstyle="->", lw=0.45, color="#555555"),
    )
    ax_tm.set_xscale("log")
    ax_tm.set_yscale("symlog", linthresh=1.5)
    ax_tm.set_xlim(0.007, 45)
    ax_tm.set_ylim(-0.6, 650)
    ax_tm.set_yticks([0, 10, 100])
    ax_tm.set_yticklabels(["0%", "10%", "$10^2$"])
    ax_tm.set_xlabel("mean advise time (s)", labelpad=1.0)
    ax_tm.set_ylabel("regret (%)", labelpad=0.8)
    _panel_header(ax_tm, "(d) Regret vs. time", pad=2.0)
    ax_tm.grid(True, which="major", lw=0.3, alpha=0.38, zorder=0)
    ax_tm.tick_params(pad=1.2)

    return _save(fig, out_dir / "eval_pq_multicol")


# ==============================================================================
# 4. Figure 12: Lakehouse Byte-Cut Layouts, Hudi Rho & Cold DuckDB + Spark SQL
# ==============================================================================
def build_engines_bytecut(out_dir: Path) -> Path:
    eng_doc = json.loads((EXP_DIR / "engines_bytecut.json").read_text(encoding="utf-8"))
    hudi_doc = json.loads((EXP_DIR / "hudi_sfc_correlation.json").read_text(encoding="utf-8"))

    eng_r0_y = (0.486, 0.892)  # Dedicated 66.0 pt band for 10 non-overlapping 5.7 pt engine rows
    eng_r1_y = (0.106, 0.292)
    eng_mid_leg_y = 0.384
    fig, (ax_nyc, ax_tpc, ax_hc, ax_sp) = _make_aligned_2x2(
        left_x0=0.225, right_x1=0.985, wspace_frac=0.112,
        fig_h=2.26, row0_y=eng_r0_y, row1_y=eng_r1_y,
    )

    top_handles = [
        Line2D([], [], marker="o", color="0.25", linestyle="none", markersize=3.2, label="measured GB"),
        Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor="0.25", linestyle="none", markersize=3.2, label="advisor pred."),
        Line2D([], [], marker="*", color="black", linestyle="none", markersize=4.6, label="pick (0% reg.)"),
    ]
    fig.legend(
        handles=top_handles, ncol=3, loc="upper center", bbox_to_anchor=(0.56, TOP_LEG_Y),
        frameon=False, borderpad=0.05, borderaxespad=0.0, columnspacing=0.75, handlelength=0.9, handletextpad=0.28, fontsize=BODY_PT - 1.3,
    )

    rows_spec = [
        ("hudi", "hudi.clustering.linear", "Linear", "LINEAR"),
        ("hudi", "hudi.clustering.zorder", "Z-order", "ZORDER"),
        ("hudi", "hudi.clustering.hilbert", "Hilbert", "HILBERT"),
        ("iceberg", "iceberg.rewrite.sort.linear", "Sort", "LINEAR"),
        ("iceberg", "iceberg.rewrite.zorder", "Z-order", "ZORDER"),
        ("iceberg", "iceberg.rewrite.hilbert", "Hilbert", "HILBERT"),
        ("delta", "delta.optimize.zorder", "Z-order", "ZORDER"),
        ("delta", "delta.optimize.zorder.sorted", "+sorted", "ZORDER"),
        ("delta", "delta.liquid.hilbert", "Hilbert", "HILBERT"),
        ("delta", "delta.liquid.hilbert.sorted", "+sorted", "HILBERT"),
    ]
    ys: List[float] = []
    sep_ys: List[float] = []
    y_cur = 1.0
    prev_e = None
    for eng_k, _, _, _ in rows_spec:
        if prev_e is not None and eng_k != prev_e:
            sep_ys.append(y_cur - 0.35)
            y_cur += 0.30
        ys.append(y_cur)
        y_cur += 1.0
        prev_e = eng_k

    by_key: Dict[Tuple[str, str, Optional[str], int], Dict[str, Any]] = {}
    for r in eng_doc["layouts"]:
        by_key[(r["engine"], r["dataset"], r["method"], r["tasks"])] = r
    picks_t4 = {(s["engine"], s["dataset"]): s["chosenMethod"] for s in eng_doc["selections"] if s["tasks"] == 4}

    for col_i, (ax, ds_k, ds_lbl) in enumerate([
        (ax_nyc, "nyc", "(a) NYC (as-is 94–143G)"),
        (ax_tpc, "tpch", "(b) TPC-H (as-is 63–94G)"),
    ]):
        as_is_gbs = [
            by_key[(e_k, ds_k, None, 1)]["heldOutWideMB"] / 1e3
            for e_k in ("hudi", "iceberg", "delta")
            if (e_k, ds_k, None, 1) in by_key
        ]
        if not as_is_gbs:
            as_is_gbs = [
                r["heldOutWideMB"] / 1e3
                for r in eng_doc["layouts"]
                if r["dataset"] == ds_k and r["method"] in (None, "as_is")
            ]
        max_asis = max(as_is_gbs)

        near_vals = []
        for (eng_k, m_id, _, _), yy in zip(rows_spec, ys):
            rec = by_key.get((eng_k, ds_k, m_id, 4))
            if not rec:
                continue
            act_gb = rec["heldOutWideMB"] / 1e3
            pred_gb = (rec["heldOutPredictedV"] * (rec["tableMB"] / max(1, rec["predictedUnits"]))) / 1e3
            if act_gb < 0.65 * max_asis:
                near_vals.extend([act_gb, pred_gb])

        span = max(near_vals) - min(near_vals) + 2.0
        x_lo = max(0.0, min(near_vals) - 0.22 * span)
        x_hi = max(near_vals) + 0.16 * span
        ax.set_xlim(x_lo, x_hi)

        for sy in sep_ys:
            ax.axhline(sy, color="#cccccc", lw=0.4, ls="-", zorder=1)

        for (eng_k, m_id, _, c_fam), yy in zip(rows_spec, ys):
            rec = by_key.get((eng_k, ds_k, m_id, 4))
            if not rec:
                continue
            col_c = CURVE_COLORS[c_fam]
            mk_c = CURVE_MARKERS[c_fam]
            act_gb = rec["heldOutWideMB"] / 1e3
            pred_gb = (rec["heldOutPredictedV"] * (rec["tableMB"] / max(1, rec["predictedUnits"]))) / 1e3
            is_pick = picks_t4.get((eng_k, ds_k)) == m_id

            if act_gb >= 0.65 * max_asis:
                ax.text(0.97, yy, f"{act_gb:.0f} GB →", transform=ax.get_yaxis_transform(),
                        ha="right", va="center", fontsize=NOTE_PT - 0.7, color=col_c)
                continue

            ax.plot([act_gb, pred_gb], [yy, yy], color=col_c, lw=0.65, zorder=2)
            ax.plot([pred_gb], [yy], marker=mk_c, markersize=2.8, markerfacecolor="white",
                    markeredgecolor=col_c, markeredgewidth=0.65, zorder=3)
            ax.plot([act_gb], [yy], marker=mk_c, markersize=2.8, color=col_c, zorder=4)
            if is_pick:
                star_x = max(x_lo + 0.05 * (x_hi - x_lo), min(act_gb, pred_gb) - 0.09 * (x_hi - x_lo))
                ax.plot([star_x], [yy], marker="*", markersize=4.2, color="black", zorder=5)

        ax.set_ylim(ys[-1] + 0.55, ys[0] - 0.58)
        ax.set_yticks(ys)
        if col_i == 0:
            ax.set_yticklabels([r[2] for r in rows_spec], fontsize=6.0)
            for e_name, e_disp in (("hudi", "Hudi"), ("iceberg", "Iceb."), ("delta", "Delta")):
                e_ys = [yy for (ek, _, _, _), yy in zip(rows_spec, ys) if ek == e_name]
                ax.annotate(
                    e_disp, xy=(-0.64, 0.5 * (e_ys[0] + e_ys[-1])),
                    xycoords=("axes fraction", "data"), rotation=90,
                    ha="center", va="center", fontsize=6.0, fontweight="bold",
                    annotation_clip=False,
                )
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0, pad=1.8)
        ax.tick_params(axis="x", pad=0.8)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        _panel_header(ax, ds_lbl)
        ax.grid(True, axis="x", lw=0.3, alpha=0.38, zorder=0)

    h_nyc = hudi_doc["datasets"]["nyc"]
    pooled_nyc = h_nyc["pooled_query_x_hudi_layout_correlations"]
    clust_t1 = h_nyc["per_query_correlations_by_hudi_layout"]["hudi.clustering.hilbert_T1"]
    m_keys = ["Fine_SFC_CL", "Cert_U_t", "BlockBox_V_10", "Hudi_Advisor_V"]
    m_lbls = ["$C_L$", "$U_t$", "$V_{10}$", "$V$"]
    rho_mb = [pooled_nyc[k]["vs_hudi_wide_mb"]["spearman_rho"] for k in m_keys]
    rho_spk = [clust_t1[k]["vs_hudi_spark_native_ms"]["spearman_rho"] for k in m_keys]

    xh = np.arange(len(m_keys))
    wh = 0.35
    ax_hc.bar(xh - wh / 2, rho_mb, width=wh, color=CURVE_COLORS["HILBERT"], zorder=3)
    ax_hc.bar(xh + wh / 2, rho_spk, width=wh, color=CURVE_COLORS["LINEAR"], zorder=3)
    ax_hc.set_xticks(xh)
    ax_hc.set_xticklabels(m_lbls, fontsize=BODY_PT - 1.4)
    ax_hc.set_ylim(0, 1.15)
    ax_hc.set_yticks([0.0, 0.5, 1.0])
    ax_hc.set_ylabel("Hudi $\\rho$", labelpad=1.2)
    _panel_header(ax_hc, "(c) Hudi SFC corr.", pad=2.0)
    ax_hc.grid(True, axis="y", lw=0.3, alpha=0.38, zorder=0)
    ax_hc.tick_params(pad=1.2)

    hc_handles = [
        Patch(facecolor=CURVE_COLORS["HILBERT"], label="Wide MB"),
        Patch(facecolor=CURVE_COLORS["LINEAR"], label="Spark ms"),
    ]
    fig.legend(
        handles=hc_handles, ncol=2, loc="center", bbox_to_anchor=(0.355, eng_mid_leg_y),
        frameon=False, borderpad=0.1, columnspacing=0.55, handlelength=0.95, handletextpad=0.25, fontsize=NOTE_PT - 0.2,
    )

    eng_names = ["Hudi", "Iceb.", "Delta"]
    eng_ids = ("hudi", "iceberg", "delta")
    duck_tpc = [by_key[(e, "tpch", picks_t4[(e, "tpch")], 4)]["sqlSpeedupVsAsIs"] for e in eng_ids]
    duck_nyc = [by_key[(e, "nyc", picks_t4[(e, "nyc")], 4)]["sqlSpeedupVsAsIs"] for e in eng_ids]
    spk_tpc = [by_key[(e, "tpch", picks_t4[(e, "tpch")], 4)]["sparkNativeSpeedupVsAsIs"] for e in eng_ids]
    spk_nyc = [by_key[(e, "nyc", picks_t4[(e, "nyc")], 4)]["sparkNativeSpeedupVsAsIs"] for e in eng_ids]

    duck_gmean = [float(np.sqrt(dn * dt)) for dn, dt in zip(duck_nyc, duck_tpc)]
    spk_gmean = [float(np.sqrt(sn * st)) for sn, st in zip(spk_nyc, spk_tpc)]

    xs_e = np.arange(len(eng_ids))
    we = 0.35
    b1 = ax_sp.bar(xs_e - we / 2, duck_gmean, width=we, color=CURVE_COLORS["ZORDER"], zorder=3)
    b2 = ax_sp.bar(xs_e + we / 2, spk_gmean, width=we, color="#4e79a7", zorder=3)
    for bp in b1:
        v = bp.get_height()
        ax_sp.text(bp.get_x() + bp.get_width() / 2 - 0.03, v + 0.35, f"{v:.1f}×", ha="center", va="bottom", fontsize=NOTE_PT - 0.85)
    for bp in b2:
        v = bp.get_height()
        ax_sp.text(bp.get_x() + bp.get_width() / 2 + 0.04, v + 0.35, f"{v:.1f}×", ha="center", va="bottom", fontsize=NOTE_PT - 0.85)
    ax_sp.set_xticks(xs_e)
    ax_sp.set_xticklabels(eng_names, fontsize=BODY_PT - 1.3)
    ax_sp.set_ylim(0, 14.2)
    ax_sp.set_yticks([0, 5, 10])
    ax_sp.set_ylabel("speedup (×)", labelpad=1.0)
    _panel_header(ax_sp, "(d) Cold & Spark SQL", pad=2.0)
    ax_sp.grid(True, axis="y", lw=0.3, alpha=0.38, zorder=0)
    ax_sp.tick_params(pad=1.2)

    sp_handles = [
        Patch(facecolor=CURVE_COLORS["ZORDER"], label="Cold DuckDB"),
        Patch(facecolor="#4e79a7", label="Spark SQL"),
    ]
    fig.legend(
        handles=sp_handles, ncol=2, loc="center", bbox_to_anchor=(0.815, eng_mid_leg_y),
        frameon=False, borderpad=0.1, columnspacing=0.55, handlelength=0.95, handletextpad=0.25, fontsize=NOTE_PT - 0.2,
    )

    return _save(fig, out_dir / "eval_engines_bytecut")


# ==============================================================================
# 5. NEW Figure 13: Scale Phase Transition (SF1->100 & NYC 168M) + Dynamic D1/D2
# ==============================================================================
def build_scale_dynamic(out_dir: Path) -> Path:
    sd_doc = json.loads((EXP_DIR / "scale_dynamic_multidim.json").read_text(encoding="utf-8"))
    m1 = sd_doc["module1_sf_scaling_crossover"]
    m2 = sd_doc["module2_dynamic_maintenance"]

    fig, (ax_ns, ax_sf, ax_d1, ax_d2) = _make_aligned_2x2(left_x0=0.145, right_x1=0.985, wspace_frac=0.155)

    top_handles = [
        Line2D([], [], color=CURVE_COLORS["LINEAR"], lw=1.1, ls="--", label="LINEAR"),
        Line2D([], [], color=CURVE_COLORS["ZORDER"], marker="^", ms=2.8, lw=1.0, label="ZORDER"),
        Line2D([], [], color=CURVE_COLORS["HILBERT"], marker="D", ms=2.8, lw=1.1, label="HILBERT"),
        Line2D([], [], color=CURVE_COLORS["HILBERT"], ls=":", lw=1.0, label="HC (128 MB)"),
    ]
    fig.legend(
        handles=top_handles, ncol=4, loc="upper center", bbox_to_anchor=(0.54, TOP_LEG_Y),
        frameon=False, borderpad=0.05, borderaxespad=0.0, columnspacing=0.60, handlelength=1.35, handletextpad=0.28, fontsize=BODY_PT - 1.3,
    )

    nyc_64 = sorted([r for r in m1["nyc_scale_crossover"] if r["rg_target_mb"] == 64], key=lambda x: x["rows"])
    nyc_128 = sorted([r for r in m1["nyc_scale_crossover"] if r["rg_target_mb"] == 128], key=lambda x: x["rows"])
    xs_n = np.arange(len(nyc_64))
    x_lbl_n = ["1M", "5M", "14M", "50M", "168M"]
    zc_rel = [r["actual_rgs"]["ZORDER"] / r["actual_rgs"]["LINEAR"] for r in nyc_64]
    hc_rel = [r["actual_rgs"]["HILBERT"] / r["actual_rgs"]["LINEAR"] for r in nyc_64]
    hc_128_rel = [r["actual_rgs"]["HILBERT"] / r["actual_rgs"]["LINEAR"] for r in nyc_128]

    ax_ns.axhline(1.0, color=CURVE_COLORS["LINEAR"], lw=1.0, ls="--", zorder=2)
    ax_ns.plot(xs_n, zc_rel, color=CURVE_COLORS["ZORDER"], marker="^", ms=2.9, lw=1.0, zorder=3)
    ax_ns.plot(xs_n, hc_rel, color=CURVE_COLORS["HILBERT"], marker="D", ms=2.9, lw=1.1, zorder=4)
    ax_ns.plot(xs_n, hc_128_rel, color=CURVE_COLORS["HILBERT"], ls=":", lw=1.0, zorder=3)
    ax_ns.axvline(2.5, color="#888888", lw=0.6, ls=":")
    ax_ns.text(2.58, 1.62, "$n^\\star$", fontsize=NOTE_PT - 0.3, color="#444444", ha="left", va="top")
    ax_ns.set_xticks(xs_n)
    ax_ns.set_xticklabels(x_lbl_n, fontsize=BODY_PT - 1.6)
    ax_ns.set_ylim(0.44, 1.78)
    ax_ns.set_yticks([0.5, 1.0, 1.5])
    ax_ns.set_ylabel("RGs / LINEAR", labelpad=1.2)
    _panel_header(ax_ns, "(a) NYC scale crossover")
    ax_ns.grid(True, axis="y", lw=0.3, alpha=0.38, zorder=0)
    ax_ns.tick_params(pad=1.1)

    sf_64 = sorted([r for r in m1["tpch_sf_crossover"] if r["rg_target_mb"] == 64], key=lambda x: x["sf"])
    sf_128 = sorted([r for r in m1["tpch_sf_crossover"] if r["rg_target_mb"] == 128], key=lambda x: x["sf"])
    xs_sf = np.arange(len(sf_64))
    sf_lbls = [str(r["sf"]) for r in sf_64]
    ss_key64 = "ship_supp_2D_actual_rgs" if "ship_supp_2D_actual_rgs" in sf_64[0] else "ship_supp_2D_pred_rgs"
    ss_key128 = "ship_supp_2D_actual_rgs" if "ship_supp_2D_actual_rgs" in sf_128[0] else "ship_supp_2D_pred_rgs"
    zc_sf = [r[ss_key64]["ZORDER"] / r[ss_key64]["LINEAR"] for r in sf_64]
    hc_sf64 = [r[ss_key64]["HILBERT"] / r[ss_key64]["LINEAR"] for r in sf_64]
    hc_sf128 = [r[ss_key128]["HILBERT"] / r[ss_key128]["LINEAR"] for r in sf_128]

    ax_sf.axhline(1.0, color=CURVE_COLORS["LINEAR"], lw=1.0, ls="--", zorder=2)
    ax_sf.plot(xs_sf, zc_sf, color=CURVE_COLORS["ZORDER"], marker="^", ms=2.7, lw=0.95, zorder=3)
    ax_sf.plot(xs_sf, hc_sf64, color=CURVE_COLORS["HILBERT"], marker="D", ms=2.7, lw=1.1, zorder=4)
    ax_sf.plot(xs_sf, hc_sf128, color=CURVE_COLORS["HILBERT"], ls=":", lw=1.0, zorder=3)
    ax_sf.axvline(2.5, color="#888888", lw=0.6, ls=":")
    ax_sf.text(2.6, 2.48, "$\\mathrm{SF}^\\star{=}10$", fontsize=NOTE_PT - 0.5, color="#444444", ha="left", va="top")
    ax_sf.annotate(
        f"{hc_sf64[-1]:.2f}×", xy=(6.0, hc_sf64[-1]), xytext=(5.25, 1.38),
        fontsize=NOTE_PT - 0.55, fontweight="bold", color=CURVE_COLORS["HILBERT"], ha="center", va="bottom",
        arrowprops=dict(arrowstyle="->", lw=0.45, color=CURVE_COLORS["HILBERT"]),
    )
    ax_sf.set_xticks(xs_sf)
    ax_sf.set_xticklabels(sf_lbls, fontsize=BODY_PT - 1.5)
    ax_sf.set_ylim(0.16, 2.76)
    ax_sf.set_yticks([0.5, 1.5, 2.5])
    _panel_header(ax_sf, "(b) TPC-H SF1–100 (2D)")
    ax_sf.grid(True, axis="y", lw=0.3, alpha=0.38, zorder=0)
    ax_sf.tick_params(pad=1.1)

    d1 = m2["D1_streaming_microbatch_policies"]
    pols = [
        ("No_Rewrite", "No"),
        ("Periodic_Every_10", "P10"),
        ("WAIR_Boundary_Incremental", "WR"),
        ("AutoLiquid_Sampled_KD", "AL"),
        ("Ours_DeltaH_Benefit_Gate", "Ours"),
    ]
    x_d1 = np.arange(len(pols))
    q_io = [d1[k]["query_read_rgs"] / 1e3 for k, _ in pols]
    m_io = [(d1[k]["rewrite_io_rgs"] + d1[k]["advise_io_rgs"]) / 1e3 for k, _ in pols]
    ax_d1.bar(x_d1, q_io, width=0.50, color=CURVE_COLORS["LINEAR"], zorder=3)
    ax_d1.bar(x_d1, m_io, bottom=q_io, width=0.50, color=CURVE_COLORS["ZORDER"], zorder=3)
    tot_max_d1 = max(qi + mi for qi, mi in zip(q_io, m_io))
    y_top_d1 = tot_max_d1 * 1.18
    tot_ours = q_io[-1] + m_io[-1]
    tot_wair = d1["WAIR_Boundary_Incremental"]["total_io_rgs"] / 1e3
    pct_vs_wair = round(100.0 * (1.0 - tot_ours / max(1e-9, tot_wair)))
    ax_d1.text(x_d1[-1] - 0.08, tot_ours + 0.04 * y_top_d1, f"{tot_ours:.0f}k\n(−{pct_vs_wair}%)", ha="center", va="bottom",
               fontsize=NOTE_PT - 0.7, fontweight="bold", color="#1b5e20")
    ax_d1.set_xticks(x_d1)
    ax_d1.set_xticklabels([lbl for _, lbl in pols], fontsize=BODY_PT - 1.9)
    ax_d1.set_ylim(0, y_top_d1)
    ax_d1.yaxis.set_major_locator(MaxNLocator(3))
    ax_d1.set_ylabel("total I/O ($10^3$ RGs)", labelpad=1.0)
    _panel_header(ax_d1, "(c) D1: 50-batch stream", pad=2.0)
    ax_d1.grid(True, axis="y", lw=0.3, alpha=0.38, zorder=0)
    ax_d1.tick_params(pad=1.1)

    d1_handles = [
        Patch(facecolor=CURVE_COLORS["LINEAR"], label="Query"),
        Patch(facecolor=CURVE_COLORS["ZORDER"], label="Rewrite"),
    ]
    fig.legend(
        handles=d1_handles, ncol=2, loc="center", bbox_to_anchor=(0.315, MID_LEG_Y),
        frameon=False, borderpad=0.1, columnspacing=0.6, handlelength=0.95, handletextpad=0.25, fontsize=NOTE_PT - 0.2,
    )

    d2 = m2["D2_domain_expansion_dyadic_doubling"]
    exp_f = [r["domain_expansion_factor"] for r in d2]
    err_clamp = [r["Direct_Clamp_rel_error_pct"] for r in d2]
    err_ours = [r["ZeroRescan_Dyadic_rel_error_pct"] for r in d2]
    ax_d2.plot(exp_f, err_clamp, color=CURVE_COLORS["VIOL"], marker="^", ms=3.0, lw=1.05, ls="--", zorder=3)
    ax_d2.plot(exp_f, err_ours, color=CURVE_COLORS["HILBERT"], marker="D", ms=3.0, lw=1.15, zorder=4)
    ax_d2.text(3.96, err_clamp[-1] * 1.35, f"{err_clamp[-1]:.0f}%", ha="right", va="bottom", fontsize=NOTE_PT - 0.5, color=CURVE_COLORS["VIOL"])
    ax_d2.text(
        4.0, 4.2,
        f"{err_ours[-1]:.1f}% ({d2[-1]['cumulative_doubling_ram_ms']:.1f}ms)",
        ha="right", va="bottom", fontsize=NOTE_PT - 0.6, fontweight="bold", color=CURVE_COLORS["HILBERT"],
    )
    ax_d2.set_yscale("symlog", linthresh=3.0)
    ax_d2.set_xlim(0.85, 4.22)
    ax_d2.set_xticks([1, 2, 3, 4])
    ax_d2.set_xticklabels(["1×", "2×", "3×", "4×"])
    ax_d2.set_ylim(-0.4, 8500)
    ax_d2.set_yticks([0, 10, 1000])
    ax_d2.set_yticklabels(["0%", "10%", "$10^3$"])
    ax_d2.set_xlabel("domain expansion factor", labelpad=0.8, fontsize=BODY_PT - 1.5)
    ax_d2.set_ylabel("error (%)", labelpad=0.8)
    _panel_header(ax_d2, "(d) D2: Domain doubling", pad=2.0)
    ax_d2.grid(True, which="major", lw=0.3, alpha=0.38, zorder=0)
    ax_d2.tick_params(pad=1.1)

    d2_handles = [
        Line2D([], [], color=CURVE_COLORS["VIOL"], marker="^", ms=2.8, lw=1.0, ls="--", label="Clamp"),
        Line2D([], [], color=CURVE_COLORS["HILBERT"], marker="D", ms=2.8, lw=1.1, label="$N{\\to}2N$"),
    ]
    fig.legend(
        handles=d2_handles, ncol=2, loc="center", bbox_to_anchor=(0.795, MID_LEG_Y),
        frameon=False, borderpad=0.1, columnspacing=0.6, handlelength=1.25, handletextpad=0.25, fontsize=NOTE_PT - 0.2,
    )

    return _save(fig, out_dir / "eval_scale_dynamic")


# ==============================================================================
# 6. NEW Figure 14: Hudi Q1-Q6 Archetypes, 4-Phase Shift & d=1..6 Multi-Dim
# ==============================================================================
def build_hudi_multidim(out_dir: Path) -> Path:
    hw_doc = json.loads((EXP_DIR / "hudi_workloads.json").read_text(encoding="utf-8"))
    sd_doc = json.loads((EXP_DIR / "scale_dynamic_multidim.json").read_text(encoding="utf-8"))
    cd_doc = json.loads((EXP_DIR / "c_cert_and_dims.json").read_text(encoding="utf-8"))

    fig, (ax_qa, ax_ws, ax_md, ax_st) = _make_aligned_2x2(left_x0=0.145, right_x1=0.985, wspace_frac=0.155)

    top_handles = [
        Patch(facecolor=CURVE_COLORS["LINEAR"], label="LINEAR"),
        Patch(facecolor=CURVE_COLORS["ZORDER"], label="ZORDER"),
        Patch(facecolor=CURVE_COLORS["HILBERT"], label="HILBERT"),
        Line2D([], [], marker="*", color="black", linestyle="none", markersize=4.6, label="$V_\\cup$ (0% reg.)"),
    ]
    fig.legend(
        handles=top_handles, ncol=4, loc="upper center", bbox_to_anchor=(0.54, TOP_LEG_Y),
        frameon=False, borderpad=0.05, borderaxespad=0.0, columnspacing=0.60, handlelength=0.95, handletextpad=0.28, fontsize=BODY_PT - 1.3,
    )

    arch = hw_doc["q1_to_q6_archetypes"]["archetypes"]
    q_specs = [
        ("Q1", arch["Q1_narrow_strip_1D_dominant"]["actual_retained_rgs"], arch["Q1_narrow_strip_1D_dominant"]["V_union_pick"]),
        ("Q2", arch["Q2_isotropic_small_2D"]["actual_retained_rgs"], arch["Q2_isotropic_small_2D"]["V_union_pick"]),
        ("Q3", arch["Q3_dyadic_geohash_coarse_RG"]["actual_retained_rgs"], arch["Q3_dyadic_geohash_coarse_RG"]["V_union_pick"]),
        ("Q4", arch["Q4_diagonal_band_crossover"]["fine_RG_high_SF"]["actual_retained_rgs"], arch["Q4_diagonal_band_crossover"]["fine_RG_high_SF"]["V_pick"]),
        ("Q5", arch["Q5_multi_hotspot_OR_disjunction"]["actual_retained_rgs"], arch["Q5_multi_hotspot_OR_disjunction"]["V_union_pick"]),
        ("Q6", arch["Q6_string_prefix_plus_spatial"]["actual_retained_rgs"], arch["Q6_string_prefix_plus_spatial"]["V_union_pick"]),
    ]
    xq = np.arange(len(q_specs))
    curves = ("LINEAR", "ZORDER", "HILBERT")
    offs = (-0.25, 0.0, 0.25)
    for c_i, c_name in enumerate(curves):
        norm_v = [rgs[c_name] / min(rgs.values()) for _, rgs, _ in q_specs]
        bars = ax_qa.bar(xq + offs[c_i], norm_v, width=0.23, color=CURVE_COLORS[c_name], zorder=3)
        for q_i, (_, _, pick_c) in enumerate(q_specs):
            if pick_c == c_name:
                b = bars[q_i]
                ax_qa.plot(b.get_x() + b.get_width() / 2, 1.0 + 0.22, marker="*", markersize=3.8, color="black", zorder=5)

    ax_qa.set_xticks(xq)
    ax_qa.set_xticklabels([q[0] for q in q_specs], fontsize=BODY_PT - 1.6)
    ax_qa.set_ylim(0, 3.48)
    ax_qa.set_yticks([1.0, 2.0, 3.0])
    ax_qa.set_ylabel("RGs / optimal", labelpad=1.2)
    _panel_header(ax_qa, "(a) Hudi Q1–Q6 archetypes")
    ax_qa.grid(True, axis="y", lw=0.3, alpha=0.38, zorder=0)
    ax_qa.tick_params(pad=1.1)

    ws = hw_doc["workload_shift_timeline"]
    phases = ws["phases"]
    cum_static, cum_react, cum_ours = [], [], []
    s_acc = r_acc = o_acc = 0.0
    for idx, ph in enumerate(phases):
        s_acc += ph["phase_read_rgs"]["Static_Initial"]
        r_acc += ph["phase_read_rgs"]["Reactive_AlwaysSwitch"] + (749 if idx in (1, 2) else 0)
        o_acc += ph["phase_read_rgs"]["Ours_ZeroRescan_Amortized"] + (749 if idx == 2 else 0)
        cum_static.append(s_acc / 1e3)
        cum_react.append(r_acc / 1e3)
        cum_ours.append(o_acc / 1e3)

    xp = np.arange(len(phases))
    ax_ws.plot(xp, cum_static, color=CURVE_COLORS["INGEST"], marker="o", ms=2.8, lw=1.0, ls="--", zorder=3)
    ax_ws.plot(xp, cum_react, color=CURVE_COLORS["ZORDER"], marker="^", ms=2.8, lw=0.95, ls=":", zorder=3)
    ax_ws.plot(xp, cum_ours, color=CURVE_COLORS["HILBERT"], marker="D", ms=2.9, lw=1.15, zorder=4)
    ax_ws.text(2.92, cum_static[-1] + 6, "Static 224k", ha="right", va="bottom", fontsize=NOTE_PT - 0.6, color="#555555")
    ax_ws.text(3.05, cum_ours[-1] + 14, "Ours 63k", ha="right", va="bottom", fontsize=NOTE_PT - 0.6, fontweight="bold", color=CURVE_COLORS["HILBERT"])
    ax_ws.set_xticks(xp)
    ax_ws.set_xticklabels(["P1", "P2*", "P3", "P4"], fontsize=BODY_PT - 1.4)
    ax_ws.set_ylim(0, 272)
    ax_ws.set_yticks([0, 100, 200])
    ax_ws.set_ylabel("cum. $10^3$ RGs", labelpad=0.8)
    _panel_header(ax_ws, "(b) 4-phase shift (6.8 ms)")
    ax_ws.grid(True, axis="y", lw=0.3, alpha=0.38, zorder=0)
    ax_ws.tick_params(pad=1.1)

    m4 = sd_doc["module4_multidim_d1_to_4"]["workloads"]
    cand_keys = [
        ("1D_LEX_c0", "1D"),
        ("2D_HILBERT_c01", "2D"),
        ("3D_LBMC_Uneven_8_5_3", "3B*"),
        ("3D_HILBERT_c012", "3D"),
        ("4D_HILBERT_c0123", "4D"),
    ]
    w_specs = [
        ("W1_dominant_1_to_2_cols", "W1(123)", CURVE_COLORS["LINEAR"]),
        ("W2_simultaneous_4_cols_coarse_RG", "W2(123)", CURVE_COLORS["ZORDER"]),
        ("W3_simultaneous_4_cols_fine_1024_RG", "W3(1k)", CURVE_COLORS["HILBERT"]),
    ]
    xm = np.arange(len(cand_keys))
    wm = 0.25
    ax_md.axhline(1.0, color="#888888", lw=0.55, ls="--", zorder=2)
    for w_i, (wk, _, wcol) in enumerate(w_specs):
        act = m4[wk]["actual_retained_rgs"]
        base_2d = act["2D_HILBERT_c01"]
        vals = [act[ck] / base_2d for ck, _ in cand_keys]
        ax_md.bar(xm + (w_i - 1) * wm, vals, width=0.23, color=wcol, zorder=3)
    ax_md.annotate(
        "0.68×", xy=(4 + wm, 0.68), xytext=(4.32, 1.62),
        fontsize=NOTE_PT - 0.7, fontweight="bold", color=CURVE_COLORS["HILBERT"], ha="center", va="bottom",
        arrowprops=dict(arrowstyle="->", lw=0.45, color=CURVE_COLORS["HILBERT"]),
    )
    ax_md.set_xticks(xm)
    ax_md.set_xticklabels([lbl for _, lbl in cand_keys], fontsize=BODY_PT - 1.5)
    ax_md.set_ylim(0, 3.05)
    ax_md.set_yticks([0.0, 1.5, 3.0])
    ax_md.set_ylabel("RGs / 2D HC", labelpad=1.2)
    _panel_header(ax_md, "(c) $d{=}1..4$ RG dilution", pad=2.0)
    ax_md.grid(True, axis="y", lw=0.3, alpha=0.38, zorder=0)
    ax_md.tick_params(pad=1.1)

    md_handles = [Patch(facecolor=wcol, label=wlbl) for _, wlbl, wcol in w_specs]
    fig.legend(
        handles=md_handles, ncol=3, loc="center", bbox_to_anchor=(0.320, MID_LEG_Y),
        frameon=False, borderpad=0.1, columnspacing=0.45, handlelength=0.85, handletextpad=0.22, fontsize=NOTE_PT - 0.3,
    )

    st_rows = [r for r in cd_doc["nd_counter_and_moore"]["rows"] if r["d"] >= 3 and abs(r["selectivity"] - 1e-4) < 1e-9]
    ds_st = [r["d"] for r in st_rows]
    worst_st = [r["worst_case_d_fact_8_pow_d"] for r in st_rows]
    act_st = [r["mean_active_states_HC"] for r in st_rows]
    ax_st.plot(ds_st, worst_st, color=CURVE_COLORS["VIOL"], marker="^", ms=2.9, lw=1.0, ls="--", zorder=3)
    ax_st.plot(ds_st, act_st, color=CURVE_COLORS["HILBERT"], marker="D", ms=3.0, lw=1.15, zorder=4)
    ax_st.text(6.0, act_st[-1] * 2.1, "0.002%", ha="right", va="bottom", fontsize=NOTE_PT - 0.6, fontweight="bold", color=CURVE_COLORS["HILBERT"])
    ax_st.set_yscale("log")
    ax_st.set_xlim(2.65, 6.35)
    ax_st.set_xticks([3, 4, 5, 6])
    ax_st.set_ylim(2e2, 6e8)
    ax_st.yaxis.set_major_locator(LogLocator(base=1000.0, numticks=4))
    ax_st.yaxis.set_minor_formatter(NullFormatter())
    ax_st.set_xlabel("dimension $d$", labelpad=0.8, fontsize=BODY_PT - 1.5)
    ax_st.set_ylabel("HC states", labelpad=0.8)
    _panel_header(ax_st, "(d) Active states vs. $d!8^d$", pad=2.0)
    ax_st.grid(True, which="major", lw=0.3, alpha=0.38, zorder=0)
    ax_st.tick_params(pad=1.1)

    st_handles = [
        Line2D([], [], color=CURVE_COLORS["VIOL"], marker="^", ms=2.7, lw=1.0, ls="--", label="$d!8^d$"),
        Line2D([], [], color=CURVE_COLORS["HILBERT"], marker="D", ms=2.7, lw=1.1, label="active"),
    ]
    fig.legend(
        handles=st_handles, ncol=2, loc="center", bbox_to_anchor=(0.805, MID_LEG_Y),
        frameon=False, borderpad=0.1, columnspacing=0.55, handlelength=1.2, handletextpad=0.25, fontsize=NOTE_PT - 0.2,
    )

    return _save(fig, out_dir / "eval_hudi_multidim")


def build_india_rtree_figures(out_dir: Path) -> List[Path]:
    """Render Figure 8 IND panels (maps + k) and Figure 9 sensitivity when india_rtree.{json,npz} exist."""
    ind_json_p = EXP_DIR / "india_rtree.json"
    ind_npz_p = EXP_DIR / "india_rtree_plot.npz"
    if not (ind_json_p.exists() and ind_npz_p.exists()):
        return []

    import pandas as pd
    from tools.plot_eval_rankspace import (
        FIGURE_LINES, LINES, PANELS, draw_sweep, k_panel, plot_style, _legend_handles,
    )

    ind_doc = json.loads(ind_json_p.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = np.load(ind_npz_p, allow_pickle=False)
    n = int(npz["n"][0])
    gx = pd.DataFrame({
        "x1": npz["gx_x1"], "y1": npz["gx_y1"], "x2": npz["gx_x2"], "y2": npz["gx_y2"],
        "k": npz["gx_k"], "A": npz["gx_A"], "U_H": npz["gx_UH"], "RSR": npz["gx_RSR"],
    })
    gy = pd.DataFrame({
        "x1": npz["gy_x1"], "y1": npz["gy_y1"], "x2": npz["gy_x2"], "y2": npz["gy_y2"],
        "k": npz["gy_k"], "A": npz["gy_A"], "U_H": npz["gy_UH"], "RSR": npz["gy_RSR"],
    })
    g_all = pd.concat([gx, gy], ignore_index=True)

    # Match exact shared row limits across Tiger, IND, NYC, and AUS (1..3840*3 reads, max k=194,575*1.5)
    max_rsr = max(3840.0, float(g_all["RSR"].max()))
    max_k = max(194575.0, float(g_all["k"].max()))
    reads_maps = (1.0, max_rsr * 3.0)
    reads_k = (1.0 / 1.5, max_rsr * 3.0)
    answers_lim = max_k * 1.5

    fy1, fy2 = int(gx.y1.iloc[0]), int(gx.y2.iloc[0])
    fx1, fx2 = int(gy.x1.iloc[0]), int(gy.x2.iloc[0])
    frame = {
        "points": (npz["pts_rx"] / n, npz["pts_ry"] / n),
        "boxes": (
            npz["lv2_minx"] / n, npz["lv2_miny"] / n,
            (npz["lv2_maxx"] + 1) / n, (npz["lv2_maxy"] + 1) / n,
        ),
        "bands": ((fy1 / n, fy2 / n), (fx1 / n, fx2 / n)),
        "centres": ((gx.x1 + gx.x2).to_numpy() / 2 / n, (gy.y1 + gy.y2).to_numpy() / 2 / n),
        "view": (0.0, 1.0, 0.0, 1.0),
        "labels": ("$x$ rank / $n$", "$y$ rank / $n$"),
        "geo": False,
        "min_band_pt": 0.0,
    }

    p_maps = out_dir / "eval_rs_sweep_ind_maps.pdf"
    p_k = out_dir / "eval_rs_sweep_ind.pdf"
    draw_sweep(frame, gx, gy, p_maps, panel=PANELS[4], reads=reads_maps, title="IND")
    k_panel(g_all, p_k, reads=reads_k, answers=answers_lim, title="IND")

    # Figure 9: 10M IND (HC) Sensitivity 2x2
    sens = ind_doc["sensitivity_10m_hc"]
    panels = [
        ("query area (fraction of $n^2$)", pd.DataFrame(sens["by_area"]).T, None),
        ("aspect ratio", pd.DataFrame(sens["by_aspect"]).T, [1, 4, 16]),
        ("fanout $B$", pd.DataFrame(sens["by_fanout"]).T, [4, 16, 64, 256]),
        ("histogram bits $\\ell$", pd.DataFrame(sens["by_ell"]).T, [int(k) for k in sens["by_ell"].keys()]),
    ]
    for idx_p, (lbl, tbl, tks) in enumerate(panels):
        tbl.index = [float(x) if idx_p == 0 else int(float(x)) for x in tbl.index]
        tbl.sort_index(inplace=True)

    p_sens = out_dir / "eval_rs_sensitivity.pdf"
    with plt.rc_context(plot_style()):
        fig, axes = plt.subplots(2, 2, figsize=(3.33, 2.55))
        for i, (ax, (label, table, ticks)) in enumerate(zip(axes.ravel(), panels)):
            for col, _, style in LINES:
                if col in table.columns:
                    ax.plot(table.index, table[col], marker="o", ms=1.8, **style)
            ax.set_yscale("log")
            low, high = np.log10(ax.get_ylim())
            if np.floor(high) - np.ceil(low) < 1:
                ax.set_ylim(10 ** np.floor(low), 10 ** np.ceil(high))
            ax.yaxis.set_minor_formatter(NullFormatter())
            if i < 3:
                ax.set_xscale("log")
                ax.xaxis.set_major_locator(LogLocator(numticks=9))
            if ticks is not None:
                ax.set_xticks(ticks)
                ax.set_xticklabels([str(v) for v in ticks])
                ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.set_xlabel(label, labelpad=1)
            ax.grid(True, which="major", lw=0.3, alpha=0.5)
            ax.tick_params(pad=1)
        axes[0, 0].set_ylabel("node reads", labelpad=2)
        axes[1, 0].set_ylabel("node reads", labelpad=2)
        fig.legend(
            handles=_legend_handles(["A", "U_H", "RSR"], FIGURE_LINES), loc="upper center", ncol=4,
            frameon=False, handlelength=1.5, handletextpad=0.4, columnspacing=0.9, borderaxespad=0.1,
        )
        fig.subplots_adjust(left=0.12, right=0.98, bottom=0.145, top=0.875, wspace=0.28, hspace=0.55)
        fig.savefig(p_sens)
        plt.close(fig)

    return [p_maps, p_k, p_sens]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--paper", action="store_true", help="Copy generated PDFs into paper/figs/")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    builders = [
        build_cost_speed,
        build_rs_mechanisms,
        build_parquet_multicol,
        build_engines_bytecut,
        build_scale_dynamic,
        build_hudi_multidim,
    ]
    for fn in builders:
        pdf = fn(args.out)
        print(f"Wrote {pdf} ({pdf.stat().st_size // 1024} KB)")
        if args.paper and PAPER_FIGS.exists():
            dst = PAPER_FIGS / pdf.name
            shutil.copy2(pdf, dst)
            print(f"  -> Copied to {dst}")

    for ind_pdf in build_india_rtree_figures(args.out):
        print(f"Wrote {ind_pdf} ({ind_pdf.stat().st_size // 1024} KB)")
        if args.paper and PAPER_FIGS.exists():
            dst = PAPER_FIGS / ind_pdf.name
            shutil.copy2(ind_pdf, dst)
            print(f"  -> Copied to {dst}")


if __name__ == "__main__":
    main()
