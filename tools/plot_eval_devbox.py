#!/usr/bin/env python3
"""Generate publication-ready PVLDB Section 6 figures from synced Windows DevBox exp_results/*.json.

Produces (in artifacts/eval-devbox-figs/ as both .pdf and 240-dpi .png for visual inspection,
and copies vector PDFs to paper/figs/ when --paper is passed):
  1. eval_cost_speed.pdf       -- Section 6.2.2: C local-cost latency vs. run enumeration (2D p=8..32 & 2D-4D cubes)
  2. eval_pq_multicol.pdf      -- Section 6.3:   SF10 (60M) & NYC (14M) 9-candidate Parquet selection, SQL time & correlation
  3. eval_engines_bytecut.pdf  -- Section 6.4:   10M-row 16 MB byte-cut Hudi/Iceberg/Delta layouts & Apache Hudi SFC correlation
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.eval_cost_speed import figure as draw_cost_speed_figure
from tools.paper_fonts import BODY_PT, NOTE_PT, PLOT_SIZES, rc as paper_rc

EXP_DIR = ROOT / "exp_results"
OUT_DIR = ROOT / "artifacts" / "eval-devbox-figs"
PAPER_FIGS = ROOT / "paper" / "figs"

# Consistent curve palette across paper figures (matching eval_pq / eval_engines / eval_cost_speed)
CURVE_COLORS = {
    "INGEST": "#7f7f7f",
    "LINEAR": "#1f77b4",
    "LEX": "#1f77b4",
    "ZORDER": "#ff7f0e",
    "ZC": "#ff7f0e",
    "HILBERT": "#2ca02c",
    "HC": "#2ca02c",
}
CURVE_MARKERS = {
    "INGEST": "o",
    "LINEAR": "s",
    "ZORDER": "^",
    "HILBERT": "D",
}


def build_cost_speed(out_dir: Path) -> Path:
    from tools.eval_cost_speed import COLORS, CURVES, MARKERS, METHODS, draw, shown

    data = json.loads((EXP_DIR / "cost_speed_windows.json").read_text(encoding="utf-8"))
    bits_rows = data["panel_a_bits_p8_to_p32"]["csv_rows"]
    dims_rows = data["panel_b_dims_d2_to_d4_p16"]["csv_rows"]
    stem = out_dir / "eval_cost_speed"

    plt.rcParams.update({
        **paper_rc(**PLOT_SIZES),
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
    })
    style = {
        (m, c): dict(
            color=COLORS[c], linestyle=ls, linewidth=1.2 if m == "ours" else 0.8,
            marker=MARKERS[c], markersize=3.2, markeredgewidth=0.7,
            markerfacecolor=COLORS[c] if m == "ours" else "white",
        )
        for m, _, ls in METHODS for c in CURVES
    }
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(3.76, 2.15), sharey=True,
        gridspec_kw={"width_ratios": (2.3, 1.3), "wspace": 0.06},
    )
    bounds = [
        draw(left, shown(bits_rows), "bits", style),
        draw(right, dims_rows, "dims", style, lower=(3, 2, "left", "center")),
    ]
    lowest, highest = min(b[0] for b in bounds), max(b[1] for b in bounds)
    left.set_yscale("log")
    left.yaxis.set_major_locator(LogLocator(numticks=9))
    left.set_ylim(10 ** np.floor(np.log10(lowest)), 2.5 * (10 ** np.ceil(np.log10(highest))))
    left.yaxis.set_minor_formatter(NullFormatter())
    xa, xb = left.get_xticks(), right.get_xticks()
    left.set_xlim(xa[0] - 1.2, xa[-1] + 6.3)
    right.set_xlim(xb[0] - 1.45, xb[-1] + 1.7)
    left.set_xlabel("(a) grid precision $p$", labelpad=1)
    right.set_xlabel("(b) dimensions $d$", labelpad=1)
    left.text(0.04, 0.95, "$d=2$", transform=left.transAxes, ha="left", va="top", fontsize=BODY_PT - 1)
    right.text(0.04, 0.95, "$p=16$", transform=right.transAxes, ha="left", va="top", fontsize=BODY_PT - 1)
    left.set_ylabel("time per query ($\\mu$s)", labelpad=1)
    for ax in (left, right):
        ax.grid(True, which="major", axis="y", linewidth=0.3, alpha=0.4)
        ax.tick_params(pad=1)
    handles = [Line2D([], [], label=f"{c}, {name}", **style[m, c]) for m, name, _ in METHODS for c in CURVES]
    fig.subplots_adjust(left=0.14, right=0.99, bottom=0.19, top=0.82, wspace=0.06)
    a, b = left.get_position(), right.get_position()
    fig.legend(
        handles=handles, ncol=2, loc="lower center",
        bbox_to_anchor=((a.x0 + b.x1) / 2, a.y1 + 0.01),
        frameon=False, handlelength=2.2, columnspacing=1.2, handletextpad=0.4, borderaxespad=0.0,
    )
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.01)
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", pad_inches=0.01, dpi=240)
    plt.close(fig)
    return stem.with_suffix(".pdf")


def build_parquet_multicol(out_dir: Path) -> Path:
    pq_doc = json.loads((EXP_DIR / "parquet_multicol.json").read_text(encoding="utf-8"))
    plt.rcParams.update({
        **paper_rc(**PLOT_SIZES),
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
    })

    fig = plt.figure(figsize=(3.54, 2.50))
    gs = fig.add_gridspec(2, 2, height_ratios=(1.18, 0.94), hspace=0.45, wspace=0.34)

    # ---------- Top Row: 9 Multi-Column Candidates Held-Out Wide GB (NYC 14M & TPC-H SF10 60M) ----------
    ds_specs = [
        ("nyc", "(a) NYC (14M, 18 cols)", [("pickup_lonlat", "Pick."), ("dropoff_lonlat", "Drop."), ("dist_fare", "Dist.")]),
        ("tpch", "(b) SF10 (60M, 16 cols)", [("ship_receipt", "Ship"), ("commit_supp", "Com."), ("order_part", "Ord.")]),
    ]
    curves = ("LINEAR", "ZORDER", "HILBERT")
    offsets = (-0.25, 0.0, 0.25)

    for col_i, (ds_key, ds_title, pair_labels) in enumerate(ds_specs):
        ax = fig.add_subplot(gs[0, col_i])
        rep = pq_doc["datasets"][ds_key]
        layouts = rep["layouts"]
        picked = rep["selectors"]["Score_10"]["pick"]
        ing_gb = layouts["INGEST"]["hold_wide_mb"] / 1e3

        x_base = np.arange(len(pair_labels))
        max_gb = 0.0
        for c_idx, c_name in enumerate(curves):
            vals_gb = [layouts[f"{p_key}:{c_name}"]["hold_wide_mb"] / 1e3 for p_key, _ in pair_labels]
            max_gb = max(max_gb, max(vals_gb))
            bars = ax.bar(
                x_base + offsets[c_idx],
                vals_gb,
                width=0.23,
                color=CURVE_COLORS[c_name],
                edgecolor="none",
                label=c_name[:3] if c_name != "LINEAR" else "LEX",
                zorder=3,
            )
            for p_idx, (p_key, _) in enumerate(pair_labels):
                cid = f"{p_key}:{c_name}"
                if cid == picked:
                    b = bars[p_idx]
                    ax.plot(
                        b.get_x() + b.get_width() / 2,
                        b.get_height() * 1.22 if ds_key == "tpch" else b.get_height() + max_gb * 0.07,
                        marker="*", markersize=5.2, color="black", zorder=5,
                    )

        ax.axhline(ing_gb, color=CURVE_COLORS["INGEST"], ls="--", lw=0.8, zorder=2)
        if ds_key == "tpch":
            ax.set_yscale("log")
            ax.set_ylim(20, ing_gb * 2.7)
            ax.text(0.03, ing_gb * 1.12, f"INGEST {ing_gb:.0f} GB",
                    transform=ax.get_yaxis_transform(), fontsize=NOTE_PT - 0.2,
                    color="#444444", ha="left", va="bottom")
        else:
            ax.set_ylim(0, ing_gb * 1.22)
            ax.text(0.03, ing_gb + ing_gb * 0.03, f"INGEST {ing_gb:.0f} GB",
                    transform=ax.get_yaxis_transform(), fontsize=NOTE_PT - 0.2,
                    color="#444444", ha="left", va="bottom")

        ax.set_xticks(x_base)
        ax.set_xticklabels([lbl for _, lbl in pair_labels])
        ax.set_title(ds_title, fontsize=BODY_PT - 0.5, fontweight="bold", pad=2.5)
        if col_i == 0:
            ax.set_ylabel("wide scan (GB)", labelpad=1.5)
        ax.grid(True, axis="y", lw=0.3, alpha=0.4, zorder=0)
        ax.tick_params(pad=1.2)

    # Shared legend above top row
    leg_handles = [
        Patch(facecolor=CURVE_COLORS["LINEAR"], label="LINEAR"),
        Patch(facecolor=CURVE_COLORS["ZORDER"], label="ZORDER"),
        Patch(facecolor=CURVE_COLORS["HILBERT"], label="HILBERT"),
        Line2D([], [], marker="*", color="black", linestyle="none", markersize=5.0, label="Score$_{10}$ pick"),
    ]
    fig.legend(
        handles=leg_handles, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.03),
        frameon=False, columnspacing=0.8, handlelength=1.1, handletextpad=0.3, fontsize=BODY_PT - 1,
    )

    # ---------- Bottom-Left: Monotonic SFC-Cost Correlation Staircase (Spearman rho vs Wide-MB) ----------
    ax_corr = fig.add_subplot(gs[1, 0])
    stages = ["Fine\n$C_L$", "Cert.\n$U_t$", "Block\n$V_{10}$"]
    nyc_hc = pq_doc["datasets"]["nyc"]["sfc_cost_correlations"]["per_query_on_primary_layouts"]["pickup_lonlat:HILBERT"]
    tpc_hc = pq_doc["datasets"]["tpch"]["sfc_cost_correlations"]["per_query_on_primary_layouts"]["ship_receipt:HILBERT"]
    rho_nyc = [
        nyc_hc["Fine_SFC_CL"]["primary_2d_vs_wide_mb"]["spearman_rho"],
        nyc_hc["Cert_U_t"]["primary_2d_vs_wide_mb"]["spearman_rho"],
        nyc_hc["BlockBox_V_10"]["primary_2d_vs_wide_mb"]["spearman_rho"],
    ]
    rho_tpc = [
        tpc_hc["Fine_SFC_CL"]["primary_2d_vs_wide_mb"]["spearman_rho"],
        tpc_hc["Cert_U_t"]["primary_2d_vs_wide_mb"]["spearman_rho"],
        tpc_hc["BlockBox_V_10"]["primary_2d_vs_wide_mb"]["spearman_rho"],
    ]
    xs_c = np.arange(len(stages))
    ax_corr.plot(xs_c, rho_nyc, color="#2ca02c", marker="D", ms=3.4, lw=1.1, label="NYC")
    ax_corr.plot(xs_c, rho_tpc, color="#1f77b4", marker="s", ms=3.3, lw=1.1, ls="--", label="SF10")
    for xi, yn, yt in zip(xs_c, rho_nyc, rho_tpc):
        dx = 0.14 if xi == 0 else (-0.12 if xi == 2 else 0.0)
        ax_corr.text(xi + dx, max(yn, yt) + 0.015, f"{max(yn, yt):.2f}", ha="center", va="bottom", fontsize=NOTE_PT - 0.3)
    ax_corr.set_xlim(-0.28, 2.28)
    ax_corr.set_xticks(xs_c)
    ax_corr.set_xticklabels(stages)
    ax_corr.set_ylim(0.75, 1.065)
    ax_corr.set_ylabel("Spearman $\\rho$ (MB)", labelpad=1.5)
    ax_corr.set_title("(c) Cost vs. scan MB", fontsize=BODY_PT - 0.5, fontweight="bold", pad=2.5)
    ax_corr.grid(True, axis="y", lw=0.3, alpha=0.4)
    ax_corr.legend(loc="lower right", frameon=False, fontsize=NOTE_PT, handlelength=1.4, labelspacing=0.2)
    ax_corr.tick_params(pad=1.2)

    # ---------- Bottom-Right: Advising Latency (s) on SF10 & NYC vs SampleSort ----------
    ax_tm = fig.add_subplot(gs[1, 1])
    sel_keys = [
        ("SampleSort_1pct", "SS-1%"),
        ("Score_8", "Sc.$_8$"),
        ("Score_10", "Sc.$_{10}$"),
        ("SampleSort_5pct", "SS-5%"),
    ]
    t_nyc = [
        pq_doc["datasets"]["nyc"]["selectors"][k].get("time_ms", pq_doc["datasets"]["nyc"]["selectors"][k].get("time_ms_median")) / 1e3
        for k, _ in sel_keys
    ]
    t_tpc = [
        pq_doc["datasets"]["tpch"]["selectors"][k].get("time_ms", pq_doc["datasets"]["tpch"]["selectors"][k].get("time_ms_median")) / 1e3
        for k, _ in sel_keys
    ]
    xt = np.arange(len(sel_keys))
    w_s = 0.34
    ax_tm.bar(xt - w_s / 2, t_nyc, width=w_s, color="#2ca02c", alpha=0.85, label="NYC")
    ax_tm.bar(xt + w_s / 2, t_tpc, width=w_s, color="#1f77b4", alpha=0.85, label="SF10")
    ax_tm.set_xticks(xt)
    ax_tm.set_xticklabels([lbl for _, lbl in sel_keys])
    ax_tm.set_ylabel("advise time (s)", labelpad=1.5)
    ax_tm.set_ylim(0, max(t_tpc) * 1.22)
    ax_tm.set_title("(d) Selector time (0% reg.)", fontsize=BODY_PT - 0.5, fontweight="bold", pad=2.5)
    ax_tm.grid(True, axis="y", lw=0.3, alpha=0.4)
    ax_tm.tick_params(pad=1.2)

    stem = out_dir / "eval_pq_multicol"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.015)
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", pad_inches=0.015, dpi=240)
    plt.close(fig)
    return stem.with_suffix(".pdf")


def build_engines_bytecut(out_dir: Path) -> Path:
    eng_doc = json.loads((EXP_DIR / "engines_bytecut.json").read_text(encoding="utf-8"))
    hudi_doc = json.loads((EXP_DIR / "hudi_sfc_correlation.json").read_text(encoding="utf-8"))

    plt.rcParams.update({
        **paper_rc(**PLOT_SIZES),
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
    })

    fig = plt.figure(figsize=(3.54, 2.86))
    gs = fig.add_gridspec(2, 2, height_ratios=(1.42, 0.88), hspace=0.58, wspace=0.38)

    # Maintenance rows in display order (matching original eval_engines.pdf layout!)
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
    y_cur = 1.0
    prev_e = None
    for eng_k, _, _, _ in rows_spec:
        if prev_e is not None and eng_k != prev_e:
            y_cur += 0.45
        ys.append(y_cur)
        y_cur += 1.0
        prev_e = eng_k

    # Index T=4 layouts and selections from engines_bytecut.json
    by_key: Dict[Tuple[str, str, Optional[str], int], Dict[str, Any]] = {}
    for r in eng_doc["layouts"]:
        by_key[(r["engine"], r["dataset"], r["method"], r["tasks"])] = r
    picks_t4 = {(s["engine"], s["dataset"]): s["chosenMethod"] for s in eng_doc["selections"] if s["tasks"] == 4}

    for col_i, (ds_k, ds_lbl) in enumerate([("nyc", "(a) NYC (10M, T=4)"), ("tpch", "(b) TPC-H (10M, T=4)")]):
        ax = fig.add_subplot(gs[0, col_i])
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
        for (eng_k, m_id, _, c_fam), yy in zip(rows_spec, ys):
            rec = by_key.get((eng_k, ds_k, m_id, 4))
            if not rec:
                continue
            act_gb = rec["heldOutWideMB"] / 1e3
            pred_gb = (rec["heldOutPredictedV"] * (rec["tableMB"] / max(1, rec["predictedUnits"]))) / 1e3
            if act_gb < 0.60 * max_asis:
                near_vals.extend([act_gb, pred_gb])

        x_lo = max(0.0, min(near_vals) - 0.18 * (max(near_vals) - min(near_vals) + 2.0))
        x_hi = max(near_vals) + 0.14 * (max(near_vals) - min(near_vals) + 2.0)
        ax.set_xlim(x_lo, x_hi)

        side_tf = ax.get_yaxis_transform()
        ax.text(0.97, ys[0] - 0.85, f"as-is {min(as_is_gbs):.0f}–{max_asis:.0f} GB",
                transform=side_tf, ha="right", va="center", fontsize=NOTE_PT - 0.4, color="#555555")

        for (eng_k, m_id, lbl_m, c_fam), yy in zip(rows_spec, ys):
            rec = by_key.get((eng_k, ds_k, m_id, 4))
            if not rec:
                continue
            col_c = CURVE_COLORS[c_fam]
            mk_c = CURVE_MARKERS[c_fam]
            act_gb = rec["heldOutWideMB"] / 1e3
            pred_gb = (rec["heldOutPredictedV"] * (rec["tableMB"] / max(1, rec["predictedUnits"]))) / 1e3
            is_pick = picks_t4.get((eng_k, ds_k)) == m_id

            if act_gb >= 0.55 * max_asis:
                ax.plot([0.96], [yy], marker=">", markersize=3.0, color=col_c, transform=side_tf, clip_on=False)
                ax.text(0.91, yy, f"{act_gb:.0f} GB", transform=side_tf,
                        ha="right", va="center", fontsize=NOTE_PT - 0.3, color=col_c)
                continue

            ax.plot([act_gb, pred_gb], [yy, yy], color=col_c, lw=0.65, zorder=2)
            ax.plot([pred_gb], [yy], marker=mk_c, markersize=3.3, markerfacecolor="white",
                    markeredgecolor=col_c, markeredgewidth=0.7, zorder=3)
            ax.plot([act_gb], [yy], marker=mk_c, markersize=3.3, color=col_c, zorder=4)
            if is_pick:
                ax.plot([max(x_lo + 0.04 * (x_hi - x_lo), act_gb - 0.08 * (x_hi - x_lo))], [yy],
                        marker="*", markersize=4.8, color="black", zorder=5)

        ax.set_ylim(ys[-1] + 0.65, ys[0] - 1.55)
        ax.set_yticks(ys)
        if col_i == 0:
            ax.set_yticklabels([r[2] for r in rows_spec], fontsize=BODY_PT - 1.2)
            for e_name, e_disp in (("hudi", "Hudi"), ("iceberg", "Iceb."), ("delta", "Delta")):
                e_ys = [yy for (ek, _, _, _), yy in zip(rows_spec, ys) if ek == e_name]
                ax.annotate(
                    e_disp, xy=(-0.44, 0.5 * (e_ys[0] + e_ys[-1])),
                    xycoords=("axes fraction", "data"), rotation=90,
                    ha="center", va="center", fontsize=BODY_PT - 0.8, fontweight="bold",
                    annotation_clip=False,
                )
        else:
            ax.set_yticklabels([])
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", pad=1.0)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.set_xlabel("wide scan (GB)", labelpad=1.2)
        ax.set_title(ds_lbl, fontsize=BODY_PT - 0.5, fontweight="bold", pad=2.0)
        ax.grid(True, axis="x", lw=0.3, alpha=0.4)

    top_handles = [
        Line2D([], [], marker="o", color="0.25", linestyle="none", markersize=3.4, label="measured GB"),
        Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor="0.25", linestyle="none", markersize=3.4, label="advisor pred."),
        Line2D([], [], marker="*", color="black", linestyle="none", markersize=4.8, label="advisor pick (0% reg.)"),
    ]
    fig.legend(
        handles=top_handles, ncol=3, loc="upper center", bbox_to_anchor=(0.53, 1.03),
        frameon=False, columnspacing=0.8, handlelength=1.0, handletextpad=0.3, fontsize=BODY_PT - 1,
    )

    # ---------- Bottom-Left: Apache Hudi SFC-Cost Positive Correlation (NYC 10M) ----------
    ax_hc = fig.add_subplot(gs[1, 0])
    h_nyc = hudi_doc["datasets"]["nyc"]
    pooled_nyc = h_nyc["pooled_query_x_hudi_layout_correlations"]
    clust_t1 = h_nyc["per_query_correlations_by_hudi_layout"]["hudi.clustering.hilbert_T1"]
    m_keys = ["Fine_SFC_CL", "Cert_U_t", "BlockBox_V_10", "Hudi_Advisor_V"]
    m_lbls = ["$C_L$", "$U_t$", "$V_{10}$", "Adv.$V$"]
    rho_mb = [pooled_nyc[k]["vs_hudi_wide_mb"]["spearman_rho"] for k in m_keys]
    rho_spk = [clust_t1[k]["vs_hudi_spark_native_ms"]["spearman_rho"] for k in m_keys]

    xh = np.arange(len(m_keys))
    wh = 0.34
    ax_hc.bar(xh - wh / 2, rho_mb, width=wh, color="#2ca02c", alpha=0.90, label="Wide MB")
    ax_hc.bar(xh + wh / 2, rho_spk, width=wh, color="#1f77b4", alpha=0.85, label="Spark ms")
    ax_hc.set_xticks(xh)
    ax_hc.set_xticklabels(m_lbls)
    ax_hc.set_ylim(0, 1.16)
    ax_hc.set_ylabel("Hudi $\\rho$", labelpad=1.5)
    ax_hc.set_title("(c) Hudi SFC corr.", fontsize=BODY_PT - 0.5, fontweight="bold", pad=2.0)
    ax_hc.grid(True, axis="y", lw=0.3, alpha=0.4)
    ax_hc.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.88, edgecolor="none",
                 fontsize=NOTE_PT - 0.3, handlelength=1.0, labelspacing=0.12)
    ax_hc.tick_params(pad=1.2)

    # ---------- Bottom-Right: SQL Speedup & Break-Even Queries on Chosen T=4 Layouts ----------
    ax_sp = fig.add_subplot(gs[1, 1])
    eng_names = ["Hudi", "Iceb.", "Delta"]
    eng_ids = ("hudi", "iceberg", "delta")
    spd_nyc = [by_key[(e, "nyc", picks_t4[(e, "nyc")], 4)]["sqlSpeedupVsAsIs"] for e in eng_ids]
    spd_tpc = [by_key[(e, "tpch", picks_t4[(e, "tpch")], 4)]["sqlSpeedupVsAsIs"] for e in eng_ids]
    xs_e = np.arange(len(eng_ids))
    we = 0.34
    b_n = ax_sp.bar(xs_e - we / 2, spd_nyc, width=we, color="#ff7f0e", alpha=0.88, label="NYC")
    b_t = ax_sp.bar(xs_e + we / 2, spd_tpc, width=we, color="#1f77b4", alpha=0.88, label="TPC-H")
    for bp in (*b_n, *b_t):
        v = bp.get_height()
        ax_sp.text(bp.get_x() + bp.get_width() / 2, v + 0.25, f"{v:.1f}x", ha="center", va="bottom", fontsize=NOTE_PT - 0.5)
    ax_sp.set_xticks(xs_e)
    ax_sp.set_xticklabels(eng_names)
    ax_sp.set_ylim(0, max(spd_tpc) * 1.62)
    ax_sp.set_ylabel("SQL speedup", labelpad=1.2)
    ax_sp.set_title("(d) Query speedup (T=4)", fontsize=BODY_PT - 0.5, fontweight="bold", pad=2.0)
    ax_sp.grid(True, axis="y", lw=0.3, alpha=0.4)
    ax_sp.legend(loc="upper center", ncol=2, frameon=False, fontsize=NOTE_PT - 0.3,
                 handlelength=1.0, columnspacing=0.6, handletextpad=0.3)
    ax_sp.tick_params(pad=1.2)

    stem = out_dir / "eval_engines_bytecut"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.015)
    fig.savefig(stem.with_suffix(".png"), bbox_inches="tight", pad_inches=0.015, dpi=240)
    plt.close(fig)
    return stem.with_suffix(".pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    parser.add_argument("--paper", action="store_true", help="Copy generated PDFs into paper/figs/")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    pdfs = [
        build_cost_speed(args.out),
        build_parquet_multicol(args.out),
        build_engines_bytecut(args.out),
    ]
    for pdf in pdfs:
        print(f"Wrote {pdf} ({pdf.stat().st_size // 1024} KB)")
        if args.paper and PAPER_FIGS.exists():
            dst = PAPER_FIGS / pdf.name
            shutil.copy2(pdf, dst)
            print(f"  -> Copied to {dst}")


if __name__ == "__main__":
    main()
