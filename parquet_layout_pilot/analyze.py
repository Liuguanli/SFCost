"""Analyze measured pilot data without replacing or rerunning the measurements."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import warnings

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.sfc_cost_2d import analytical_boundary_intersections, analytical_crossings
from sfc_crossings.provenance import repository_backend, repository_source_names


FEATURES = (
    "grid_crossings", "grid_key_span", "record_crossings", "result_rows",
    "candidate_row_groups", "candidate_chunk_bytes_model",
)
TARGETS = ("trace_returned_bytes", "native_seconds_median")
TEXT_FIELDS = {"dataset", "workload", "layout", "query_id", "grid_status", "result_sha256"}
COLORS = {"HC": "#276A9C", "ZC": "#C67520", "LEX": "#31816A", "RANDOM": "#73808A"}
MARKERS = {"HC": "o", "ZC": "^", "LEX": "s", "RANDOM": "D"}


def normalize_boundary_intersection_fields(row):
    """Read historical geometric columns without reinterpreting them as crossings."""
    aliases = {
        "grid_boundary_crossings": "grid_boundary_intersections",
        "grid_boundary_feature_seconds": "grid_boundary_intersection_seconds",
    }
    for old, new in aliases.items():
        if old in row:
            if new in row and row[new] != row[old]:
                raise ValueError(f"conflicting historical and current diagnostic fields: {old}/{new}")
            warnings.warn(
                f"{old} is a historical geometric diagnostic, not crossings; reading it as {new}",
                FutureWarning, stacklevel=2,
            )
            row[new] = row.pop(old)
    return row


def read_observations(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = []
        for raw in csv.DictReader(stream):
            row = {}
            for key, value in raw.items():
                row[key] = value if key in TEXT_FIELDS else (float(value) if value else None)
                if isinstance(row[key], float) and not math.isfinite(row[key]):
                    raise ValueError(f"non-finite observation: {key}")
            rows.append(normalize_boundary_intersection_fields(row))
    return rows


def write_csv(path, rows):
    if not rows:
        raise ValueError("analysis must not silently write an empty result")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def average_ranks(values):
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values))
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2 + 1
        start = end
    return ranks


def pearson(x, y):
    x = x - x.mean()
    y = y - y.mean()
    denominator = math.sqrt(float(np.sum(x * x)) * float(np.sum(y * y)))
    return float(np.clip(np.sum(x * y) / denominator, -1, 1))


def correlation(x, y):
    if len(x) != len(y):
        raise ValueError("unpaired correlation inputs")
    present = [value is not None for value in x]
    if not any(present):
        return {"n": 0, "unique_x": 0, "unique_y": 0, "pearson": None,
                "spearman": None, "status": "not_applicable"}
    if not all(present) or any(value is None for value in y):
        raise ValueError("partially missing paired measurements must not be dropped")
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("non-finite correlation input")
    record = {
        "n": len(x), "unique_x": len(np.unique(x)), "unique_y": len(np.unique(y)),
        "pearson": None, "spearman": None, "status": "ok",
    }
    if len(x) < 3:
        record["status"] = "insufficient_pairs"
    elif record["unique_x"] < 2 and record["unique_y"] < 2:
        record["status"] = "constant_both"
    elif record["unique_x"] < 2:
        record["status"] = "constant_predictor"
    elif record["unique_y"] < 2:
        record["status"] = "constant_target"
    else:
        record["pearson"] = pearson(x, y)
        record["spearman"] = pearson(average_ranks(x), average_ranks(y))
    return record


def summarize_cells(rows, features=FEATURES):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset"], row["workload"], row["layout"]].append(row)
    summaries, correlations = [], []
    for (dataset, workload, layout), members in sorted(grouped.items()):
        def values(field):
            return np.asarray([row[field] for row in members], dtype=np.float64)
        read_bytes = values("trace_returned_bytes")
        timings = values("native_seconds_median")
        grid = [row["grid_crossings"] for row in members]
        summaries.append({
            "dataset": dataset, "workload": workload, "layout": layout, "queries": len(members),
            "actual_area_fraction": members[0]["actual_area_fraction"],
            "grid_crossings_mean": float(np.mean(grid)) if grid[0] is not None else None,
            "record_crossings_mean": float(values("record_crossings").mean()),
            "result_rows_mean": float(values("result_rows").mean()),
            "empty_queries": int(np.count_nonzero(values("result_rows") == 0)),
            "candidate_groups_mean": float(values("candidate_row_groups").mean()),
            "matching_groups_mean": float(values("matching_row_groups_oracle").mean()),
            "read_bytes_mean": float(read_bytes.mean()), "read_bytes_median": float(np.median(read_bytes)),
            "read_bytes_q25": float(np.quantile(read_bytes, 0.25)),
            "read_bytes_q75": float(np.quantile(read_bytes, 0.75)),
            "metadata_region_share_mean": float(np.mean(
                values("trace_metadata_returned_bytes") / read_bytes
            )),
            "native_seconds_mean": float(timings.mean()),
            "native_seconds_median": float(np.median(timings)),
            "native_seconds_q25": float(np.quantile(timings, 0.25)),
            "native_seconds_q75": float(np.quantile(timings, 0.75)),
            "grid_feature_seconds_median": (
                float(np.median(values("grid_feature_seconds"))) if grid[0] is not None else None
            ),
            "record_reference_seconds_median": float(np.median(values("record_reference_seconds"))),
        })
        for feature in features:
            for target in TARGETS:
                correlations.append({
                    "dataset": dataset, "workload": workload, "layout": layout,
                    "feature": feature, "target": target,
                    **correlation([row[feature] for row in members], [row[target] for row in members]),
                })
    return summaries, correlations


def pooled_correlations(rows, features=FEATURES):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["dataset"], row["layout"]].append(row)
    result = []
    for (dataset, layout), members in sorted(grouped.items()):
        for feature in features:
            for target in TARGETS:
                result.append({
                    "dataset": dataset, "layout": layout, "feature": feature, "target": target,
                    "scope": "pooled_over_five_query_ranges",
                    **correlation([row[feature] for row in members], [row[target] for row in members]),
                })
    return result


def query_centered_correlations(rows, features=("grid_crossings", "grid_key_span", "record_crossings")):
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"], row["query_id"]].append(row)
    result = []
    for dataset in sorted({row["dataset"] for row in rows}):
        for feature in features:
            for target in TARGETS:
                for candidates in ((3, 4) if feature == "record_crossings" else (3,)):
                    x, y = [], []
                    for (name, query_id), members in sorted(groups.items()):
                        if name != dataset:
                            continue
                        available = [
                            row for row in members
                            if row[feature] is not None and (candidates == 4 or row["layout"] != "RANDOM")
                        ]
                        if len(available) != candidates:
                            raise ValueError(f"incomplete matched-layout group: {dataset}/{query_id}")
                        xs = np.asarray([row[feature] for row in available])
                        ys = np.asarray([row[target] for row in available])
                        x.extend(xs - xs.mean())
                        y.extend(ys - ys.mean())
                    result.append({
                        "dataset": dataset, "feature": feature, "target": target,
                        "layouts_per_query": candidates, "scope": "within_query_centered_descriptive",
                        **correlation(x, y),
                    })
    return result


def selection_diagnostics(rows, feature="grid_crossings"):
    groups = defaultdict(list)
    for row in rows:
        if row["layout"] != "RANDOM":
            groups[row["dataset"], row["query_id"]].append(row)
    result = []
    for (dataset, query_id), members in sorted(groups.items()):
        if len(members) != 3 or {row["layout"] for row in members} != {"HC", "ZC", "LEX"}:
            raise ValueError("selection diagnostic requires all three analytical candidates")
        minimum = min(row[feature] for row in members)
        predicted = [row for row in members if row[feature] == minimum]
        best_bytes = min(row["trace_returned_bytes"] for row in members)
        if best_bytes <= 0:
            raise ValueError("zero-byte oracle needs a separately defined regret convention")
        result.append({
            "dataset": dataset, "workload": members[0]["workload"], "query_id": query_id,
            "feature": feature,
            "predicted_ties": "|".join(sorted(row["layout"] for row in predicted)),
            "predicted_count": len(predicted),
            "actual_byte_minimizers": "|".join(sorted(
                row["layout"] for row in members if row["trace_returned_bytes"] == best_bytes
            )),
            "any_predicted_minimizer_is_best": int(any(
                row["trace_returned_bytes"] == best_bytes for row in predicted
            )),
            "oracle_read_bytes": best_bytes,
            "optimistic_read_bytes": min(row["trace_returned_bytes"] for row in predicted),
            "pessimistic_read_bytes": max(row["trace_returned_bytes"] for row in predicted),
            "optimistic_regret": min(row["trace_returned_bytes"] for row in predicted) / best_bytes - 1,
            "pessimistic_regret": max(row["trace_returned_bytes"] for row in predicted) / best_bytes - 1,
        })
    return result


def fixed_layout_baselines(rows):
    groups = defaultdict(list)
    for row in rows:
        if row["layout"] != "RANDOM":
            groups[row["dataset"], row["query_id"]].append(row)
    result = []
    for dataset in sorted({row["dataset"] for row in rows}):
        for layout in ("HC", "ZC", "LEX"):
            hits, regrets, read_bytes = [], [], []
            for (name, query_id), members in groups.items():
                if name != dataset:
                    continue
                if len(members) != 3:
                    raise ValueError(f"incomplete fixed-layout comparison: {dataset}/{query_id}")
                best = min(row["trace_returned_bytes"] for row in members)
                if best <= 0:
                    raise ValueError("zero-byte oracle cannot be used for relative regret")
                actual = next(row["trace_returned_bytes"] for row in members if row["layout"] == layout)
                hits.append(actual == best)
                regrets.append(actual / best - 1)
                read_bytes.append(actual)
            result.append({
                "dataset": dataset, "layout": layout, "queries": len(hits),
                "hit_rate_including_actual_ties": float(np.mean(hits)),
                "mean_regret": float(np.mean(regrets)), "mean_read_bytes": float(np.mean(read_bytes)),
            })
    return result


def workload_selection_diagnostics(rows, feature):
    """Choose one fixed layout for each whole workload, with equal query weights."""
    groups = defaultdict(list)
    for row in rows:
        if row["layout"] != "RANDOM":
            groups[row["dataset"], row["workload"]].append(row)
            groups[row["dataset"], "ALL"].append(row)
    result = []
    for (dataset, workload), members in sorted(groups.items()):
        candidates = defaultdict(dict)
        for row in members:
            query_rows = candidates[row["layout"]]
            if row["query_id"] in query_rows:
                raise ValueError("duplicate query in workload selection")
            query_rows[row["query_id"]] = row
        if set(candidates) != {"HC", "ZC", "LEX"}:
            raise ValueError("workload selection requires HC, ZC and LEX")
        ids = set(candidates["HC"])
        if not ids or any(set(query_rows) != ids for query_rows in candidates.values()):
            raise ValueError("workload candidates must contain the same nonempty query set")
        scores = {layout: sum(row[feature] for row in query_rows.values())
                  for layout, query_rows in candidates.items()}
        actual = {layout: sum(row["trace_returned_bytes"] for row in query_rows.values())
                  for layout, query_rows in candidates.items()}
        minimum = min(scores.values())
        predicted = [layout for layout in candidates if scores[layout] == minimum]
        best = min(actual.values())
        if best <= 0:
            raise ValueError("zero-byte workload needs a separate regret convention")
        low, high = min(actual[layout] for layout in predicted), max(actual[layout] for layout in predicted)
        result.append({
            "dataset": dataset, "workload": workload, "feature": feature, "queries": len(ids),
            **{f"score_{layout}": scores[layout] for layout in ("HC", "ZC", "LEX")},
            "predicted_layouts": "|".join(sorted(predicted)),
            "actual_best_fixed_layouts": "|".join(sorted(layout for layout in actual if actual[layout] == best)),
            "best_fixed_mean_bytes": best / len(ids),
            "optimistic_mean_bytes": low / len(ids), "pessimistic_mean_bytes": high / len(ids),
            "optimistic_regret": low / best - 1, "pessimistic_regret": high / best - 1,
        })
    return result


def coefficient(record):
    labels = {
        "not_applicable": "n/a", "constant_predictor": "constant X",
        "constant_target": "constant Y", "constant_both": "constant X/Y",
        "insufficient_pairs": "too few",
    }
    return f"{record['spearman']:.3f}" if record["status"] == "ok" else labels[record["status"]]


def make_report(output, run, env, datasets, files, rows, summaries, cells, pooled, centered, selections, fixed):
    n = run["config"]["queries_per_workload"]
    lookup = {(r["dataset"], r["workload"], r["layout"], r["feature"], r["target"]): r for r in cells}
    memory = (f"{int(env['hardware']['memory_bytes']) / 2**30:g} GiB"
              if "memory_bytes" in env["hardware"] else env["hardware"]["memory_status"])
    lines = [
        "# Parquet layout pilot: measured results", "",
        "**Crossing contract:** `grid_crossings` and `record_crossings` count endpoint "
        "membership changes X. A segment with both endpoints outside contributes zero, even if "
        "its straight line passes through the query. See [boundary-intersection diagnostics]"
        "(geometric/REPORT.md) for the separate geometric quantity; it is not a crossing count.",
        "",
        f"{len(datasets)} datasets x 5 query workloads x 4 layouts = **{len(summaries)} configurations**.",
        f"Each configuration has {n} paired queries; the table contains {len(rows)} query/layout observations.",
        f"Native timings use {run['config']['repetitions']} independent fresh-connection repetitions per observation.",
        "", "## Measurement boundary", "",
        "- Primary: bytes returned by the existing unbuffered Python file trace during binding and the complete SELECT. Repeated reads count again.",
        "- Auxiliary: native DuckDB execute-plus-fetchall wall time, measured separately without trace or profiling.",
        "- These are not physical SSD bytes, cold-cache disk timings, or counts of decoded rows.",
        "- No rows are imported into DuckDB tables. Every native and traced result is checked against the independent NumPy predicate result.",
        "- Record-order crossing is an O(M) post-layout reference, not the cheap predictor. Random has no analytical grid-cost entry.",
        "", "## Environment", "",
        "| Item | Value |", "|---|---|",
        f"| Platform | {env['platform']} |",
        f"| CPU | {env['hardware']['cpu_model']} |",
        f"| Logical CPUs / query threads | {env['hardware']['logical_cpus']} / 1 |",
        f"| Physical memory | {memory} |",
        f"| Python | {env['python'].splitlines()[0]} |",
        f"| DuckDB / PyArrow / fsspec / NumPy | {env['versions']['duckdb']} / {env['versions']['pyarrow']} / {env['versions']['fsspec']} / {env['versions']['numpy']} |",
        f"| DuckDB memory limit | {env['duckdb_settings']['memory_limit']} |",
        "| Engine file / Parquet metadata cache | disabled / disabled |",
        "| OS cache / host | not purged; best-effort warm files on a shared host |",
        "", "Exact settings, source hashes, and dependency versions are in `environment.json` and `requirements-lock.txt`.",
        "", "## Data and query workloads", "",
        "| Dataset | Rows | Grid | Occupied cells | Distribution |",
        "|---|---:|---|---:|---|",
    ]
    for dataset in datasets:
        lines.append(
            f"| {dataset['dataset']} | {dataset['rows']} | {dataset['grid_side']} x {dataset['grid_side']} "
            f"| {dataset['unique_cells']} | {dataset['distribution']['kind']} |"
        )
    lines += [
        "", "Both datasets use the same ID/value vectors; only the coordinate distribution changes.",
        "The clustered data uses the recorded two-component correlated Gaussian mixture. Seeds and clipping counts are in `datasets.json`.",
        "", "| Query workload | Nominal grid area (%) | Actual grid area (%) | Queries |",
        "|---|---:|---:|---:|",
    ]
    for workload in sorted({row["workload"] for row in rows}):
        first = next(row for row in rows if row["workload"] == workload)
        lines.append(
            f"| {workload} | {100 * first['nominal_area_fraction']:g} "
            f"| {100 * first['actual_area_fraction']:.6f} | {n} |"
        )
    lines += [
        "", "Queries are square, half-open integer rectangles with fixed area within each workload and varied positions.",
        "Exactly the same query IDs and bounds are reused across both datasets and all four layouts.",
        "Window area is not data selectivity: clustered regions may contain many more or fewer qualifying records.",
        "", "| Dataset | Layout | File size (MiB) | Row groups |",
        "|---|---|---:|---:|",
    ]
    for file in files:
        lines.append(f"| {file['dataset']} | {file['layout']} | {file['bytes'] / 2**20:.3f} | {len(file['row_groups'])} |")
    lines += [
        "", f"Eight main files total **{sum(file['bytes'] for file in files) / 2**20:.3f} MiB**.",
        f"All use {run['config']['row_group_rows']} rows per group (except a possible final group), ZSTD level 3,",
        "no dictionaries or page indexes, and the same schema/projection. Actual column-chunk sizes and statistics are in `files.json`.",
        "", "## Main observations from this run", "",
    ]
    for dataset in run["datasets"]:
        valid = [row["spearman"] for row in cells if row["dataset"] == dataset
                 and row["feature"] == "grid_crossings" and row["target"] == "trace_returned_bytes"
                 and row["status"] == "ok"]
        pooled_values = [row["spearman"] for row in pooled if row["dataset"] == dataset
                         and row["feature"] == "grid_crossings" and row["target"] == "trace_returned_bytes"
                         and row["status"] == "ok"]
        if valid and pooled_values:
            lines.append(
                f"- **{dataset}:** pooled grid-crossing/byte Spearman ranges from {min(pooled_values):.3f} "
                f"to {max(pooled_values):.3f}, but the {len(valid)} defined fixed-range cells range "
                f"from {min(valid):.3f} to {max(valid):.3f}. The strong pooled association is not "
                "preserved consistently within fixed query ranges."
            )
        hc = next(row for row in fixed if row["dataset"] == dataset and row["layout"] == "HC")
        selected = [row for row in selections if row["dataset"] == dataset]
        low = float(np.mean([row["optimistic_regret"] for row in selected]))
        high = float(np.mean([row["pessimistic_regret"] for row in selected]))
        low_bytes = float(np.mean([row["optimistic_read_bytes"] for row in selected])) / 1024
        high_bytes = float(np.mean([row["pessimistic_read_bytes"] for row in selected])) / 1024
        lines.append(
            f"- **{dataset}, same {len(selected)} queries:** the minimum-crossing rule reads "
            f"{low_bytes:.2f}--{high_bytes:.2f} KiB/query on average, depending on predicted ties, "
            f"versus {hc['mean_read_bytes'] / 1024:.2f} for fixed HC. Its mean relative byte regret "
            f"is {100 * low:.2f}%--{100 * high:.2f}%, versus {100 * hc['mean_regret']:.2f}% for fixed HC."
        )
    lines += [
        "- The matched-query table below compares grid and record-order crossing on the same three "
        "structured candidates. A separate all-four record-order row exposes the influence of the random baseline.",
        "- Stronger record-order correlations are not a validated cheap estimator: that reference scans "
        "already ordered data. True result cardinality and materialized min/max statistics are also oracle information.",
        "- Dataset distribution, row-group granularity and reader overhead remain necessary modeling concerns; "
        "the correctness of the analytical grid count is a different question from its sufficiency as a physical predictor.",
        "", "## Forty configuration results", "",
        "Byte means and timing medians summarize the same query set. rho is Spearman correlation with traced returned bytes.",
        "`constant X/Y` is undefined correlation, not zero; random analytical entries are `n/a`.",
        "", "| Dataset | Workload | Layout | Mean read (KiB) | Median native (ms) | rho: grid crossing | rho: record crossing |",
        "|---|---|---|---:|---:|---|---|",
    ]
    for row in summaries:
        key = (row["dataset"], row["workload"], row["layout"])
        lines.append(
            f"| {' | '.join(key)} | {row['read_bytes_mean'] / 1024:.2f} "
            f"| {row['native_seconds_median'] * 1000:.3f} "
            f"| {coefficient(lookup[(*key, 'grid_crossings', 'trace_returned_bytes')])} "
            f"| {coefficient(lookup[(*key, 'record_crossings', 'trace_returned_bytes')])} |"
        )
    lines += [
        "", "## Pooled versus matched-query evidence", "",
        "Pooling the five ranges can produce high correlation simply because larger windows increase several costs.",
        "The following pooled coefficients must be read together with the fixed-range cells above.",
        "", "| Dataset | Layout | Pooled rho: grid crossing / bytes | Pooled rho: grid crossing / native time |",
        "|---|---|---:|---:|",
    ]
    pool_lookup = {(r["dataset"], r["layout"], r["feature"], r["target"]): r for r in pooled}
    for dataset in run["datasets"]:
        for layout in run["layouts"]:
            lines.append(
                f"| {dataset} | {layout} "
                f"| {coefficient(pool_lookup[dataset, layout, 'grid_crossings', 'trace_returned_bytes'])} "
                f"| {coefficient(pool_lookup[dataset, layout, 'grid_crossings', 'native_seconds_median'])} |"
            )
    lines += [
        "", "Subtracting each query's across-layout mean holds that query and dataset fixed.",
        "These centered correlations are descriptive, not a causal estimate or a trained prediction model.",
        "", "| Dataset | Feature | Layouts/query | Centered Pearson: bytes | Centered Spearman: bytes |",
        "|---|---|---:|---:|---:|",
    ]
    for row in centered:
        if row["target"] == "trace_returned_bytes":
            p = f"{row['pearson']:.3f}" if row["pearson"] is not None else row["status"]
            lines.append(
                f"| {row['dataset']} | {row['feature']} | {row['layouts_per_query']} | {p} | {coefficient(row)} |"
            )
    lines += [
        "", "## Crossing-only choice diagnostic", "",
        "This supplementary diagnostic minimizes grid crossing among HC/ZC/LEX and compares with the measured byte minimum.",
        "It is not a fitted estimator. Predicted ties are retained: the regret interval spans the best and worst measured cost among tied predictions.",
        "", "| Dataset | Queries | Unambiguous predictions | Unambiguous hit rate | Mean optimistic regret | Mean pessimistic regret |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for dataset in run["datasets"]:
        selected = [row for row in selections if row["dataset"] == dataset]
        unique = [row for row in selected if row["predicted_count"] == 1]
        accuracy = (f"{np.mean([row['any_predicted_minimizer_is_best'] for row in unique]):.3f}"
                    if unique else "undefined")
        lines.append(
            f"| {dataset} | {len(selected)} | {len(unique)} | {accuracy} "
            f"| {np.mean([row['optimistic_regret'] for row in selected]):.3f} "
            f"| {np.mean([row['pessimistic_regret'] for row in selected]):.3f} |"
        )
    lines += [
        "", "Fixed-layout references below use the same complete query sets and the same HC/ZC/LEX byte oracle.",
        "Their hit rates include actual-cost ties, so rates across layouts need not sum to one.",
        "Compare mean regret on all queries, rather than comparing these hit rates with the different unambiguous-prediction subset above.",
        "", "| Dataset | Fixed layout | Queries | Hit rate including ties | Mean regret | Mean read (KiB) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in fixed:
        lines.append(
            f"| {row['dataset']} | {row['layout']} | {row['queries']} "
            f"| {row['hit_rate_including_actual_ties']:.3f} | {row['mean_regret']:.3f} "
            f"| {row['mean_read_bytes'] / 1024:.2f} |"
        )
    lines += [
        "", "## Reader and cardinality diagnostics", "",
        "The following HC rows illustrate the interpretation using all five predefined ranges on both datasets.",
        "The raw correlation table also contains the other layouts. Returned-row counts and materialized metadata are diagnostic oracles.",
        "The final column is the mean per-query fraction of returned bytes lying in the Parquet header/footer region;",
        "it does not include metadata-driven read-ahead into column data.",
        "", "| Dataset | Range | rho: record crossing | rho: result rows | rho: candidate groups | rho: candidate chunk bytes | Header/footer share (%) |",
        "|---|---|---|---|---|---|---:|",
    ]
    for row in summaries:
        if row["layout"] != "HC":
            continue
        prefix = (row["dataset"], row["workload"], "HC")
        values = [coefficient(lookup[(*prefix, feature, "trace_returned_bytes")])
                  for feature in ("record_crossings", "result_rows", "candidate_row_groups",
                                  "candidate_chunk_bytes_model")]
        lines.append(
            f"| {row['dataset']} | {row['workload']} | {' | '.join(values)} "
            f"| {100 * row['metadata_region_share_mean']:.1f} |"
        )
    lines += [
        "", "These diagnostics do not isolate a causal effect of fragmentation. In particular, record crossing can "
        "decrease as a large query includes an entire cluster, while returned rows and reader demand increase.",
        "High post-layout metadata correlation is not evidence that those statistics are free before layout construction.",
        "", "## Figures", "",
        "![Read cost](read_cost_by_range.png)", "",
        "**Read-cost figure.** Median and interquartile range across query positions, separately for each dataset and layout.",
        "The x-axis is actual window area on a log scale; the y-axis is file-interface KiB on a linear scale. Lower means fewer returned file bytes.",
        "", "![Native timings](native_time_by_range.png)", "",
        "**Timing figure.** Each query contributes its median native duration across repetitions; bands are the interquartile range across queries, not confidence intervals.",
        "The y-axis is milliseconds, including complete result consumption. It is not the traced Python-filesystem path.",
        "", "![Within-cell correlations](correlation_heatmaps.png)", "",
        "**Correlation figure.** Spearman coefficients within each dataset/range/layout cell.",
        "Numbers retain the sign; gray cells are undefined or not applicable. Grid and record-order crossing are not pooled together.",
        "", "## Interpretation limits", "",
        "- Use `correlations.csv` for both Pearson and Spearman, paired counts, and explicit zero-variance statuses. Undefined cells are not failed SQL runs.",
        "- Grid crossing has no dataset distribution input. Better record-order correlations would demonstrate a data-dependence gap, not validate the cheap analytical predictor.",
        "- The candidate-chunk model and matching-row-group counts use already materialized layouts. They are diagnostics, not free pre-layout features.",
        "- The preflight deliberately distinguishes one-group, full-file, and empty-result queries. The profiler's reported rows-scanned field is not used as decoded rows or read-group count.",
        "- The traced fsspec reader and native reader return the same records but need not have identical I/O scheduling. Traced bytes are not native filesystem timings or physical disk traffic.",
        "- This is one seeded two-dimensional synthetic-data pilot, with small row groups and a fixed narrow projection. It does not establish behavior on real lakehouse workloads, other file sizes, or other engines.",
        "- Correlations and the crossing-only diagnostic are exploratory; no held-out physical predictor has been fitted or validated.",
        "", "Raw evidence: `queries.csv`, `features.csv`, `observations.csv`, `native_timings.csv`,",
        "`traces.jsonl.gz`, `profiles.jsonl.gz`, and `preflight/report.json`.", "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def make_figures(output, run, summaries, cells):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.titlesize": 10})
    datasets, layouts = run["datasets"], run["layouts"]
    for metric, scale, ylabel, name in (
        ("read_bytes", 1 / 1024, "File-interface returned bytes (KiB)", "read_cost_by_range"),
        ("native_seconds", 1000, "Native execute + fetchall (ms)", "native_time_by_range"),
    ):
        fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.5), layout="constrained", sharey=True)
        for ax, dataset in zip(axes, datasets):
            for layout in layouts:
                group = sorted(
                    (row for row in summaries if row["dataset"] == dataset and row["layout"] == layout),
                    key=lambda row: row["actual_area_fraction"],
                )
                x = [100 * row["actual_area_fraction"] for row in group]
                y = [scale * row[f"{metric}_median"] for row in group]
                low = [scale * row[f"{metric}_q25"] for row in group]
                high = [scale * row[f"{metric}_q75"] for row in group]
                ax.plot(x, y, color=COLORS[layout], marker=MARKERS[layout],
                        markersize=4, linewidth=1.2, label=layout)
                ax.fill_between(x, low, high, color=COLORS[layout], alpha=0.12)
            ax.set_title(dataset.capitalize())
            ax.set_xscale("log")
            ax.set_xlabel("Window area (% of grid, log)")
            ax.grid(axis="y", linewidth=0.4, alpha=0.4)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0].set_ylim(bottom=0)
        axes[0].set_ylabel(ylabel)
        axes[0].legend(frameon=False, fontsize=8, ncol=2)
        fig.savefig(output / f"{name}.svg")
        fig.savefig(output / f"{name}.png", dpi=170)
        plt.close(fig)
    lookup = {(row["dataset"], row["workload"], row["layout"], row["feature"]): row
              for row in cells if row["target"] == "trace_returned_bytes"}
    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6), layout="constrained")
    abbreviations = {
        "not_applicable": "n/a", "constant_predictor": "X const",
        "constant_target": "Y const", "constant_both": "both const", "insufficient_pairs": "n < 3",
    }
    cmap = plt.get_cmap("RdBu").copy()
    cmap.set_bad("#E5E7E9")
    for row_index, feature in enumerate(("grid_crossings", "record_crossings")):
        for column, dataset in enumerate(datasets):
            ax = axes[row_index, column]
            matrix = np.full((5, 4), np.nan)
            for i in range(5):
                for j, layout in enumerate(layouts):
                    record = lookup[dataset, f"W{i + 1}", layout, feature]
                    if record["status"] == "ok":
                        matrix[i, j] = record["spearman"]
            image = ax.imshow(matrix, vmin=-1, vmax=1, cmap=cmap, aspect="auto")
            for i in range(5):
                for j, layout in enumerate(layouts):
                    record = lookup[dataset, f"W{i + 1}", layout, feature]
                    label = (f"{record['spearman']:+.2f}" if record["status"] == "ok"
                             else abbreviations[record["status"]])
                    color = "white" if record["status"] == "ok" and abs(record["spearman"]) > 0.65 else "black"
                    ax.text(j, i, label, ha="center", va="center", fontsize=8, color=color)
            ax.set_xticks(range(4), layouts)
            ax.set_yticks(range(5), [f"{100 * value:g}%" for value in run["area_fractions"]])
            ax.set_ylabel("Nominal window area")
            label = "grid membership transitions" if feature == "grid_crossings" else "record membership transitions"
            ax.set_title(f"{dataset.capitalize()}: {label}")
    fig.colorbar(image, ax=axes, label="Within-cell Spearman correlation with returned bytes", shrink=0.85)
    fig.savefig(output / "correlation_heatmaps.svg")
    fig.savefig(output / "correlation_heatmaps.png", dpi=170)
    plt.close(fig)


def analyze_geometric_run(output):
    """Compare crossings with a separate intersection diagnostic; preserve raw measurements."""
    output = Path(output)
    native_backend = repository_backend(ROOT)
    run = json.loads((output / "run.json").read_text())
    input_paths = [output / name for name in ("queries.csv", "observations.csv")]
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in input_paths}
    rows = read_observations(output / "observations.csv")
    with (output / "queries.csv").open(newline="", encoding="utf-8") as stream:
        queries = list(csv.DictReader(stream))
    by_id = {query["query_id"]: query for query in queries}
    expected_queries = 5 * run["config"]["queries_per_workload"]
    if len(by_id) != len(queries) or len(queries) != expected_queries:
        raise ValueError("geometric analysis requires the complete, unique query set")
    if (set(run["layouts"]) != {"HC", "ZC", "LEX", "RANDOM"}
            or len(run["layouts"]) != 4 or set(run["datasets"]) != {"uniform", "clustered"}
            or len(run["datasets"]) != 2):
        raise ValueError("geometric analysis requires the declared 2 x 5 x 4 pilot")
    expected = {
        (dataset, layout, query_id)
        for dataset in run["datasets"] for layout in run["layouts"] for query_id in by_id
    }
    if (len(rows) != len(expected)
            or {(row["dataset"], row["layout"], row["query_id"]) for row in rows} != expected):
        raise ValueError("geometric analysis requires all paired query/layout measurements")
    for i in range(5):
        if sum(query["workload"] == f"W{i + 1}" for query in queries) != run["config"]["queries_per_workload"]:
            raise ValueError("query workloads do not match the declared matrix")
    features, lookup = [], {}
    p = run["config"]["bits"]
    for query in queries:
        rectangle = ((int(query["x1"]), int(query["y1"])), (int(query["x2"]), int(query["y2"])))
        for layout in ("HC", "ZC", "LEX"):
            transitions = analytical_crossings(p, layout, rectangle)
            intersections = analytical_boundary_intersections(p, layout, rectangle)
            if intersections < transitions or (intersections - transitions) % 2:
                raise AssertionError("geometric and membership counts violate the passage identity")
            feature = {
                "query_id": query["query_id"], "workload": query["workload"], "layout": layout, "bits": p,
                **{key: int(query[key]) for key in ("x1", "y1", "x2", "y2")},
                "grid_crossings": transitions, "grid_boundary_intersections": intersections,
                "outside_to_outside_passages": (intersections - transitions) // 2,
            }
            features.append(feature)
            lookup[query["query_id"], layout] = feature
    for row in rows:
        if row["workload"] != by_id[row["query_id"]]["workload"]:
            raise ValueError("query and observation workload identities differ")
        if row["layout"] == "RANDOM":
            if row["grid_crossings"] is not None or row.get("grid_boundary_intersections") is not None:
                raise ValueError("random record order has no defined analytical grid metric")
            row["grid_boundary_intersections"] = None
            continue
        feature = lookup[row["query_id"], row["layout"]]
        if row["grid_crossings"] != feature["grid_crossings"]:
            raise ValueError("legacy grid_crossings do not match the endpoint-transition contract")
        if ("grid_boundary_intersections" in row
                and row["grid_boundary_intersections"] != feature["grid_boundary_intersections"]):
            raise ValueError("recorded and recomputed boundary intersections differ")
        row["grid_boundary_intersections"] = feature["grid_boundary_intersections"]
    metrics = ("grid_crossings", "grid_boundary_intersections")
    summaries, cells = summarize_cells(rows, metrics)
    pooled = pooled_correlations(rows, metrics)
    centered = query_centered_correlations(rows, metrics)
    choices = [record for metric in metrics for record in workload_selection_diagnostics(rows, metric)]
    routing = [record for metric in metrics for record in selection_diagnostics(rows, metric)]
    directory = output / "geometric"
    directory.mkdir(exist_ok=True)
    write_csv(directory / "grid_features.csv", features)
    write_csv(directory / "correlations.csv", cells)
    write_csv(directory / "pooled_correlations.csv", pooled)
    write_csv(directory / "query_centered_correlations.csv", centered)
    write_csv(directory / "workload_choices.csv", choices)
    write_csv(directory / "per_query_choices.csv", routing)
    fixed = fixed_layout_baselines(rows)
    labels = {"grid_crossings": "Crossings X", "grid_boundary_intersections": "Intersections (diagnostic)"}
    lines = [
        "# Crossings and separate boundary-intersection diagnostics", "",
        "This is a post-hoc feature analysis of the existing measured queries, not a new I/O run.",
        "Parquet files, query bounds, raw observations, traces and timings are unchanged.",
        "", "## Metric contract", "",
        "Place cell (x,y) at (x+1/2,y+1/2) and connect consecutive full-grid keys by straight segments.",
        "Crossings count adjacent endpoints with different query membership. Outside-through-outside",
        "contributes 0: it does not interrupt a run of selected cells. Exactly one endpoint inside contributes 1.",
        "Integer bounds define the rectangle. Empty and full-grid rectangles have zero crossings.",
        "",
        "`grid_crossings` is this crossing count X; `record_crossings` applies the same rule to records.",
        "`grid_boundary_intersections` is a separate straight-segment diagnostic, including two intersections",
        "per outside passage. Historical `grid_boundary_crossings` values are read only as this diagnostic.",
        "Intersections = X + 2 * outside_to_outside_passages. Only X determines local runs by endpoint correction.",
        "Neither metric is a row-group or byte count. Random record permutation has no full-grid curve here.",
        "",
        "The new analytical query path takes O(p) word operations for HC/ZC and O(1) for Linear,",
        "with constant working storage and no grid enumeration, data sample or candidate-file metadata.",
        "This complexity describes the feature calculation, not the physical reader.",
        "", "## Complete workload: one layout chosen before materialization", "",
        f"All {len(queries)} queries have equal weight. The same rectangles are used on both datasets.",
        "", "| Layout | Total crossings X | Diagnostic intersections | Uniform mean read (KiB) | Clustered mean read (KiB) |",
        "|---|---:|---:|---:|---:|",
    ]
    for layout in ("HC", "ZC", "LEX"):
        selected = [feature for feature in features if feature["layout"] == layout]
        measured = {row["dataset"]: row["mean_read_bytes"] / 1024 for row in fixed if row["layout"] == layout}
        lines.append(
            f"| {layout} | {sum(row['grid_crossings'] for row in selected)} "
            f"| {sum(row['grid_boundary_intersections'] for row in selected)} "
            f"| {measured['uniform']:.3f} | {measured['clustered']:.3f} |"
        )
    lines += [
        "", "The following choices minimize the SUM of the indicated feature and retain one layout",
        "for the entire named workload. ALL combines all five ranges; it is not per-query routing.",
        "Ties in the predicted score remain optimistic/pessimistic read-cost intervals, not free oracle tie-breaking.",
        "", "| Dataset | Workload | Metric | Predicted layout(s) | Best measured fixed layout(s) | Selected mean read (KiB) | Relative excess over best fixed (%) |",
        "|---|---|---|---|---|---:|---:|",
    ]
    for row in choices:
        lines.append(
            f"| {row['dataset']} | {row['workload']} | {labels[row['feature']]} "
            f"| {row['predicted_layouts']} | {row['actual_best_fixed_layouts']} "
            f"| {row['optimistic_mean_bytes'] / 1024:.3f}--{row['pessimistic_mean_bytes'] / 1024:.3f} "
            f"| {100 * row['optimistic_regret']:.3f}--{100 * row['pessimistic_regret']:.3f} |"
        )
    lines += [
        "", "Per-query switching is a different decision problem, retained only as a supplementary",
        "diagnostic in `per_query_choices.csv`; it is not the pre-materialization workload result.",
        "", "## Fixed-range correlations", "",
        "Spearman correlations with the original file-interface returned bytes; each row holds",
        "dataset, window size and layout fixed. Undefined/constant predictors are not zero correlations.",
        "", "| Dataset | Workload | Layout | Queries | Crossings X | Diagnostic intersections |",
        "|---|---|---|---:|---:|---:|",
    ]
    cell_lookup = {(row["dataset"], row["workload"], row["layout"], row["feature"], row["target"]): row
                   for row in cells}
    for row in summaries:
        key = row["dataset"], row["workload"], row["layout"]
        lines.append(
            f"| {' | '.join(key)} | {row['queries']} "
            f"| {coefficient(cell_lookup[(*key, 'grid_crossings', 'trace_returned_bytes')])} "
            f"| {coefficient(cell_lookup[(*key, 'grid_boundary_intersections', 'trace_returned_bytes')])} |"
        )
    lines += [
        "", "## Matched-query layout differences", "",
        "Subtract each query's across-layout mean using the same HC/ZC/LEX candidates for both metrics.",
        "These are descriptive correlations, not fitted or held-out prediction accuracy.",
        "", "| Dataset | Metric | Centered Pearson: bytes | Centered Spearman: bytes |",
        "|---|---|---:|---:|",
    ]
    for row in centered:
        if row["target"] == "trace_returned_bytes":
            pearson_value = f"{row['pearson']:.3f}" if row["pearson"] is not None else row["status"]
            lines.append(f"| {row['dataset']} | {labels[row['feature']]} | {pearson_value} | {coefficient(row)} |")
    lines += [
        "", "## Scope and provenance", "",
        "- Crossing means endpoint membership change. Old intersection reports must not be read as crossing results.",
        "- This is exploratory reanalysis, not an unseen-query validation; neither metric is a validated byte predictor.",
        "- Geometry follows the full grid; connecting consecutive occupied records is a different path.",
        "- The original FV/BV boundary routine is not assumed to be a geometric oracle. The independent reference uses exact rational segment clipping.",
        "- See `analysis.json` for input hashes, configuration and current source snapshots. No recorded old timing is relabeled as the new counter's timing.",
        "- Measurement settings and dataset definitions remain in `../REPORT.md`; the read metric is file-interface bytes, not physical SSD traffic.",
        "",
    ]
    (directory / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    sources = {}
    for source in (
        Path(__file__), ROOT / "tools/sfc_cost_2d.py", ROOT / "tools/hilbert_cost_2d_reference.py",
        *(ROOT / name for name in repository_source_names(ROOT)),
    ):
        relative = source.relative_to(ROOT)
        content = source.read_bytes()
        target = directory / "sources" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        sources[str(relative)] = hashlib.sha256(content).hexdigest()
    for path in input_paths:
        if hashlib.sha256(path.read_bytes()).hexdigest() != hashes[path.name]:
            raise ValueError("raw input changed during geometric analysis")
    analysis = {
        "schema": "crossings-and-boundary-intersections-v2",
        "crossing_semantics": "endpoint-membership-v1",
        "historical_column_aliases": {"grid_boundary_crossings": "grid_boundary_intersections"},
        "analyzed_utc": datetime.now(timezone.utc).isoformat(),
        "input_sha256": hashes, "config": run["config"], "source_sha256": sources,
        "native_crossing_backend": native_backend,
        "observations": len(rows), "configuration_cells": len(summaries), "grid_query_layout_pairs": len(features),
        "features": metrics, "feature_origin": "recomputed from query bounds and grid convention only",
        "measurements_reexecuted": False,
        "output_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.iterdir()) if path.suffix in (".csv", ".md")
        },
    }
    (directory / "analysis.json").write_text(json.dumps(analysis, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return analysis


def analyze_run(output):
    output = Path(output)
    rows = read_observations(output / "observations.csv")
    run = json.loads((output / "run.json").read_text())
    env = json.loads((output / "environment.json").read_text())
    datasets = json.loads((output / "datasets.json").read_text())
    files = json.loads((output / "files.json").read_text())
    expected_n = run["config"]["queries_per_workload"]
    if len(rows) != 40 * expected_n:
        raise ValueError("analysis requires the complete experiment, not a partial result file")
    summaries, cells = summarize_cells(rows)
    expected_cells = {
        (dataset, f"W{i + 1}", layout)
        for dataset in run["datasets"] for i in range(5) for layout in run["layouts"]
    }
    actual_cells = {(row["dataset"], row["workload"], row["layout"]) for row in summaries}
    identities = {(row["dataset"], row["layout"], row["query_id"]) for row in rows}
    if (actual_cells != expected_cells or len(identities) != len(rows)
            or any(row["queries"] != expected_n for row in summaries)):
        raise ValueError("the 40-cell matrix is incomplete or duplicated")
    analyze_geometric_run(output)
    pooled = pooled_correlations(rows)
    centered = query_centered_correlations(rows)
    selections = selection_diagnostics(rows)
    fixed = fixed_layout_baselines(rows)
    write_csv(output / "summary.csv", summaries)
    write_csv(output / "correlations.csv", cells)
    write_csv(output / "pooled_correlations.csv", pooled)
    write_csv(output / "query_centered_correlations.csv", centered)
    write_csv(output / "selection_diagnostics.csv", selections)
    write_csv(output / "fixed_layout_baselines.csv", fixed)
    make_report(output, run, env, datasets, files, rows, summaries, cells, pooled, centered, selections, fixed)
    make_figures(output, run, summaries, cells)
    analysis_source = output / "analysis_source.py"
    if Path(__file__).resolve() != analysis_source.resolve():
        shutil.copyfile(Path(__file__), analysis_source)
    analysis = {
        "observations": len(rows), "configuration_cells": len(summaries),
        "analyzed_utc": datetime.now(timezone.utc).isoformat(),
        "features": FEATURES, "targets": TARGETS,
        "correlation_records": len(cells),
        "status_counts": {status: sum(row["status"] == status for row in cells)
                          for status in sorted({row["status"] for row in cells})},
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "source_snapshot": "analysis_source.py",
        "observation_sha256": hashlib.sha256((output / "observations.csv").read_bytes()).hexdigest(),
        "limitations": "descriptive synthetic-data pilot; no causal, cold-disk, or validated-estimator claim",
    }
    (output / "analysis.json").write_text(json.dumps(analysis, indent=2, allow_nan=False) + "\n")
    return analysis


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--geometric-only", action="store_true",
                        help="write separate boundary-intersection diagnostics without replacing the main crossing analysis")
    args = parser.parse_args()
    if args.geometric_only:
        analyze_geometric_run(args.run_directory)
    else:
        analyze_run(args.run_directory)
