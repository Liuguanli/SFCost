"""Run a reproducible 2-dataset x 5-workload x 4-layout Parquet pilot."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import sys
import time

import duckdb
import fsspec
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.parquet_range_layout.demo import (
    TraceFS,
    possible,
    profile_query,
    read_summary,
    sql_literal,
)
from tools.hilbert_cost_2d_reference import hilbert_index_2d
from sfc_crossings.provenance import repository_backend, repository_source_names
from tools.sfc_cost_2d import (
    analytical_boundary_intersections, analytical_cost_pair, analytical_crossings, morton_key, summarize,
)


DATASETS = ("uniform", "clustered")
LAYOUTS = ("ZC", "HC", "LEX", "RANDOM")
AREAS = (0.0001, 0.001, 0.01, 0.05, 0.20)
COLUMNS = ("id", "x", "y", "value")
SCHEMA = pa.schema([
    pa.field("id", pa.int64(), nullable=False),
    pa.field("x", pa.int32(), nullable=False),
    pa.field("y", pa.int32(), nullable=False),
    pa.field("value", pa.int64(), nullable=False),
])
SEEDS = {"data": 20261005, "value": 1729, "queries": 271828, "shuffle": 314159, "schedule": 161803}


@dataclass(frozen=True)
class Config:
    rows: int = 131072
    queries_per_workload: int = 50
    repetitions: int = 3
    row_group_rows: int = 2048
    bits: int = 10
    compression: str = "zstd"
    compression_level: int = 3
    memory_limit: str = "512MiB"

    def validate(self):
        for name in ("rows", "queries_per_workload", "repetitions", "row_group_rows"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.bits) is not int or not 1 <= self.bits <= 20:
            raise ValueError("this pilot supports 1--20 bits per coordinate")
        if self.compression != "zstd" or self.compression_level != 3:
            raise ValueError("the controlled pilot uses ZSTD level 3")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"refusing to write an empty result table: {path}")
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def array_digest(arrays):
    digest = hashlib.sha256()
    for name in COLUMNS:
        dtype = "<i4" if name in ("x", "y") else "<i8"
        digest.update(name.encode("ascii") + b"\0")
        digest.update(np.asarray(arrays[name], dtype=dtype).tobytes())
    return digest.hexdigest()


def generate_dataset(name, config):
    if name not in DATASETS:
        raise ValueError(f"unknown dataset: {name}")
    side = 1 << config.bits
    rng = np.random.default_rng(SEEDS["data"] + DATASETS.index(name))
    clipped = [0, 0]
    if name == "uniform":
        x = rng.integers(0, side, config.rows, dtype=np.int32)
        y = rng.integers(0, side, config.rows, dtype=np.int32)
        distribution = {"kind": "independent discrete uniform", "domain": [0, side]}
    else:
        components = [
            {"weight": 0.8, "mean": [0.25, 0.30], "std": [0.03, 0.06], "rho": 0.85},
            {"weight": 0.2, "mean": [0.75, 0.70], "std": [0.08, 0.10], "rho": -0.4},
        ]
        labels = (rng.random(config.rows) >= components[0]["weight"]).astype(np.int8)
        noise = rng.standard_normal((config.rows, 2))
        continuous = np.empty((config.rows, 2))
        for index, component in enumerate(components):
            selected = labels == index
            rho = component["rho"]
            continuous[selected, 0] = component["mean"][0] + component["std"][0] * noise[selected, 0]
            continuous[selected, 1] = component["mean"][1] + component["std"][1] * (
                rho * noise[selected, 0] + math.sqrt(1 - rho * rho) * noise[selected, 1]
            )
        if not np.isfinite(continuous).all():
            raise ValueError("non-finite generated coordinates")
        clipped = [int(np.count_nonzero((continuous[:, i] < 0) | (continuous[:, i] >= 1)))
                   for i in (0, 1)]
        quantized = np.clip(np.floor(continuous * side), 0, side - 1).astype(np.int32)
        x, y = quantized[:, 0], quantized[:, 1]
        distribution = {
            "kind": "correlated Gaussian mixture, clipped to the unit square then quantized",
            "components": components,
        }
    arrays = {
        "id": np.arange(config.rows, dtype=np.int64), "x": x, "y": y,
        "value": np.random.default_rng(SEEDS["value"]).integers(
            0, 2**31 - 1, config.rows, dtype=np.int64
        ),
    }
    info = {
        "dataset": name, "rows": config.rows, "seed": SEEDS["data"] + DATASETS.index(name),
        "value_seed": SEEDS["value"], "distribution": distribution,
        "clipped_coordinate_counts": clipped, "bits": config.bits, "grid_side": side,
        "unique_cells": int(np.unique(x.astype(np.int64) * side + y).size),
        "coordinate_min": [int(x.min()), int(y.min())],
        "coordinate_max": [int(x.max()), int(y.max())],
        "logical_rows_sha256": array_digest(arrays),
    }
    return arrays, info


def generate_queries(config):
    side = 1 << config.bits
    widths = [max(1, min(side, round(side * math.sqrt(area)))) for area in AREAS]
    if len(set(widths)) != len(AREAS):
        raise ValueError("grid precision must distinguish all five query sizes")
    queries = []
    for index, area in enumerate(AREAS):
        width = widths[index]
        placements = side - width + 1
        if config.queries_per_workload > placements * placements:
            raise ValueError("not enough distinct query placements for this configuration")
        rng = np.random.default_rng(SEEDS["queries"] + index)
        seen = set()
        while len(seen) < config.queries_per_workload:
            low = (int(rng.integers(placements)), int(rng.integers(placements)))
            if low in seen:
                continue
            seen.add(low)
            queries.append({
                "query_id": f"W{index + 1}-Q{len(seen):03d}", "workload": f"W{index + 1}",
                "nominal_area_fraction": area, "actual_area_fraction": width * width / side**2,
                "width": width, "height": width, "x1": low[0], "y1": low[1],
                "x2": low[0] + width, "y2": low[1] + width, "seed": SEEDS["queries"] + index,
            })
    return queries


def bounds(query):
    return ((query["x1"], query["y1"]), (query["x2"], query["y2"]))


def matched_ids(arrays, query):
    selected = (
        (arrays["x"] >= query["x1"]) & (arrays["x"] < query["x2"])
        & (arrays["y"] >= query["y1"]) & (arrays["y"] < query["y2"])
    )
    return np.flatnonzero(selected)


def layout_indices(arrays, layout, bits):
    if layout == "RANDOM":
        return np.random.default_rng(SEEDS["shuffle"]).permutation(len(arrays["id"]))
    side = 1 << bits
    linear = arrays["x"].astype(np.int64) * side + arrays["y"]
    if layout == "LEX":
        keys = linear
    elif layout in ("HC", "ZC"):
        cells, inverse = np.unique(linear, return_inverse=True)
        encoder = (lambda cell: hilbert_index_2d(bits, int(cell // side), int(cell % side))
                   if layout == "HC" else morton_key(bits, (int(cell // side), int(cell % side))))
        cell_keys = np.fromiter((encoder(cell) for cell in cells), dtype=np.int64, count=len(cells))
        keys = cell_keys[inverse]
    else:
        raise ValueError(f"unknown layout: {layout}")
    return np.lexsort((arrays["id"], keys))


def write_parquet(path, arrays, config):
    table = pa.Table.from_pydict(arrays, schema=SCHEMA)
    pq.write_table(
        table, path, row_group_size=config.row_group_rows,
        compression=config.compression, compression_level=config.compression_level,
        use_dictionary=False, write_statistics=True, write_page_index=False,
        data_page_size=65536, store_schema=False,
    )


def inspect_parquet(path, config, expected_rows):
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != expected_rows or tuple(parquet.schema_arrow.names) != COLUMNS:
        raise AssertionError("written Parquet schema or cardinality differs")
    with path.open("rb") as stream:
        if stream.read(4) != b"PAR1":
            raise AssertionError("missing Parquet header")
        stream.seek(-8, 2)
        footer_size, magic = struct.unpack("<I4s", stream.read(8))
        if magic != b"PAR1":
            raise AssertionError("missing Parquet trailer")
    groups = []
    for index in range(parquet.num_row_groups):
        group = parquet.metadata.row_group(index)
        expected = min(config.row_group_rows, expected_rows - index * config.row_group_rows)
        if group.num_rows != expected:
            raise AssertionError("unexpected row-group boundary")
        columns = {}
        for column_index, name in enumerate(COLUMNS):
            column = group.column(column_index)
            stats = column.statistics
            if stats is None or not stats.has_min_max or stats.null_count != 0:
                raise AssertionError("expected complete numeric min/max statistics")
            if column.compression != "ZSTD" or "RLE_DICTIONARY" in column.encodings:
                raise AssertionError("writer settings were not preserved")
            columns[name] = {
                "min": int(stats.min), "max": int(stats.max),
                "bytes": column.total_compressed_size, "offset": column.data_page_offset,
            }
        groups.append({"index": index, "rows": group.num_rows, "columns": columns})
    return {
        "file": path.name, "rows": expected_rows, "bytes": path.stat().st_size,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "footer_start": path.stat().st_size - footer_size - 8,
        "created_by": parquet.metadata.created_by, "row_groups": groups,
    }


def metadata_model(inventory, query):
    candidates, byte_count, rows = [], 0, 0
    for group in inventory["row_groups"]:
        columns = group["columns"]
        if (possible(columns["x"], query["x1"], query["x2"])
                and possible(columns["y"], query["y1"], query["y2"])):
            candidates.append(group["index"])
            byte_count += sum(columns[name]["bytes"] for name in COLUMNS)
            rows += group["rows"]
    return candidates, byte_count, rows


def connect(config):
    connection = duckdb.connect()
    try:
        connection.execute("SET threads=1")
        connection.execute("SET memory_limit=" + sql_literal(config.memory_limit))
        connection.execute("SET enable_external_file_cache=false")
        connection.execute("SET parquet_metadata_cache=false")
    except duckdb.Error:
        connection.close()
        raise
    return connection


def query_sql(path, query):
    return (
        f"SELECT id, value FROM read_parquet({sql_literal(path)}) "
        f"WHERE x >= {query['x1']} AND x < {query['x2']} "
        f"AND y >= {query['y1']} AND y < {query['y2']}"
    )


def check_result(result, arrays, ids):
    actual = np.asarray(result, dtype=np.int64).reshape((-1, 2))
    if len(actual) != len(ids):
        raise AssertionError("SQL result cardinality differs from the Python reference")
    if len(actual):
        actual = actual[np.argsort(actual[:, 0], kind="stable")]
        if (not np.array_equal(actual[:, 0], ids)
                or not np.array_equal(actual[:, 1], arrays["value"][ids])):
            raise AssertionError("SQL returned different complete rows")
    return hashlib.sha256(actual.astype("<i8").tobytes()).hexdigest()


def traced_query(path, query, arrays, ids, config, profile_path, inventory):
    if profile_path.exists():
        raise FileExistsError(f"stale profile file: {profile_path}")
    filesystem = TraceFS({path.name: path})
    connection = connect(config)
    try:
        connection.register_filesystem(filesystem)
        sql = query_sql("trace://" + path.name, query)
        result, measured = profile_query(connection, filesystem, sql, "query", profile_path)
    finally:
        connection.close()
    result_digest = check_result(result, arrays, ids)
    events = measured["events"]
    if not events:
        raise AssertionError("fresh traced query produced no file-read evidence")
    for event in events:
        if not 0 <= event["offset"] <= event["offset"] + event["returned"] <= inventory["bytes"]:
            raise AssertionError("a recorded read extends outside the file")
    summary = read_summary(events)
    body_bytes = sum(max(
        0, min(event["offset"] + event["returned"], inventory["footer_start"])
        - max(4, event["offset"])
    ) for event in events)
    profile = measured["profile"]
    for field in ("total_bytes_read", "cumulative_rows_scanned"):
        if field not in profile:
            raise ValueError(f"required pinned-version profile field is absent: {field}")
    metrics = {
        "trace_returned_bytes": summary["returned_bytes"],
        "trace_unique_bytes": summary["unique_bytes"], "trace_read_calls": summary["read_calls"],
        "trace_body_returned_bytes": body_bytes,
        "trace_metadata_returned_bytes": summary["returned_bytes"] - body_bytes,
        "profile_total_bytes_read": profile["total_bytes_read"],
        "profile_reported_rows_scanned": profile["cumulative_rows_scanned"],
        "result_sha256": result_digest,
    }
    return metrics, events, profile


def native_query(path, query, arrays, ids, config):
    connection = connect(config)
    try:
        start = time.perf_counter_ns()
        result = connection.execute(query_sql(path, query)).fetchall()
        elapsed = (time.perf_counter_ns() - start) / 1e9
    finally:
        connection.close()
    if not math.isfinite(elapsed) or elapsed <= 0:
        raise AssertionError("invalid native wall-clock duration")
    check_result(result, arrays, ids)
    return elapsed


def preflight(output, config):
    directory = output / "preflight"
    directory.mkdir()
    size = 32768
    arrays = {
        "id": np.arange(size, dtype=np.int64), "x": np.arange(size, dtype=np.int32),
        "y": np.zeros(size, dtype=np.int32),
        "value": np.random.default_rng(123).integers(0, 2**31 - 1, size, dtype=np.int64),
    }
    control = Config(rows=size, row_group_rows=4096, memory_limit=config.memory_limit)
    path = directory / "control.parquet"
    write_parquet(path, arrays, control)
    inventory = inspect_parquet(path, control, size)
    records = {}
    for name, low, high in (("one_group", 0, 4096), ("all_groups", 0, size), ("empty", size, size + 1)):
        query = {"x1": low, "x2": high, "y1": 0, "y2": 1}
        ids = matched_ids(arrays, query)
        measured, events, profile = traced_query(
            path, query, arrays, ids, control, directory / "_profile.json", inventory
        )
        measured["native_seconds"] = native_query(path, query, arrays, ids, control)
        measured["result_rows"] = len(ids)
        measured["events"] = events
        measured["profile"] = profile
        records[name] = measured
    if not (0 < records["empty"]["trace_returned_bytes"]
            < records["one_group"]["trace_returned_bytes"]
            < records["all_groups"]["trace_returned_bytes"]):
        raise AssertionError("preflight did not establish observable row-group read pruning")
    report = {
        "inventory": inventory, "cases": records,
        "scope": "bind-plus-query bytes returned at the traced Python file boundary, not physical SSD I/O",
        "rows_scanned_policy": "recorded verbatim for auditing; never interpreted as decoded rows or read groups",
    }
    write_json(directory / "report.json", report)
    return report


def environment(config):
    connection = connect(config)
    try:
        settings = dict(connection.execute(
            "SELECT name, value FROM duckdb_settings() WHERE name IN "
            "('threads','memory_limit','enable_external_file_cache','parquet_metadata_cache',"
            "'disable_parquet_prefetching','prefetch_all_parquet_files','enable_object_cache')"
        ).fetchall())
    finally:
        connection.close()
    hardware = {"architecture": platform.machine(), "logical_cpus": os.cpu_count()}
    if sys.platform == "darwin":
        for label, key in (
            ("cpu_model", "machdep.cpu.brand_string"), ("physical_cpus", "hw.physicalcpu"),
            ("memory_bytes", "hw.memsize"),
        ):
            hardware[label] = subprocess.check_output(["sysctl", "-n", key], text=True).strip()
    else:
        hardware["cpu_model"] = platform.processor()
        hardware["memory_status"] = "not collected on this platform"
    sources = (
        "parquet_layout_pilot/run.py", "parquet_layout_pilot/analyze.py",
        "tools/sfc_cost_2d.py", "tools/hilbert_cost_2d_reference.py",
        "examples/parquet_range_layout/demo.py",
        *repository_source_names(ROOT),
    )
    return {
        "python": sys.version, "platform": platform.platform(), "hardware": hardware,
        "versions": {"duckdb": duckdb.__version__, "pyarrow": pa.__version__,
                     "numpy": np.__version__, "fsspec": fsspec.__version__},
        "duckdb_settings": settings,
        "native_crossing_backend": repository_backend(ROOT),
        "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources},
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "source_tree_may_be_dirty": True,
        "cache_protocol": {
            "fresh_connection_each_query": True, "engine_external_file_cache": False,
            "parquet_metadata_cache": False, "os_cache_cleared": False,
            "native_warmup": "one untimed complete scan of all columns in each of the eight files",
            "timing": "native execute + fetchall; excludes connection setup, checking and Python trace",
            "host_isolation": "shared host; no exclusive CPU or cold-disk claim",
        },
    }


def prepare(output, config, queries):
    directory = output / "parquet"
    directory.mkdir()
    grid = {}
    for query in queries:
        for layout in LAYOUTS:
            start = time.perf_counter_ns()
            if layout == "RANDOM":
                values = {
                    "grid_crossings": None, "grid_local_cost": None, "grid_key_span": None,
                    "grid_feature_seconds": None, "grid_status": "not_applicable_random_record_order",
                    "grid_boundary_intersections": None, "grid_boundary_intersection_seconds": None,
                }
            else:
                crossings = analytical_crossings(config.bits, layout, bounds(query))
                local, span = analytical_cost_pair(config.bits, layout, bounds(query))
                values = {
                    "grid_crossings": crossings, "grid_local_cost": local, "grid_key_span": span,
                    "grid_feature_seconds": (time.perf_counter_ns() - start) / 1e9,
                    "grid_status": "exact_grid_calculation",
                }
                boundary_start = time.perf_counter_ns()
                values["grid_boundary_intersections"] = analytical_boundary_intersections(
                    config.bits, layout, bounds(query)
                )
                values["grid_boundary_intersection_seconds"] = (time.perf_counter_ns() - boundary_start) / 1e9
            grid[query["query_id"], layout] = values
    dataset_arrays, expectations, inventories, metadata, observations = {}, {}, {}, [], []
    for dataset in DATASETS:
        arrays, info = generate_dataset(dataset, config)
        dataset_arrays[dataset] = arrays
        metadata.append(info)
        for query in queries:
            expectations[dataset, query["query_id"]] = matched_ids(arrays, query)
        for layout in LAYOUTS:
            start = time.perf_counter()
            indices = layout_indices(arrays, layout, config.bits)
            ordered = {name: arrays[name][indices] for name in COLUMNS}
            path = directory / f"{dataset}_{layout}.parquet"
            write_parquet(path, ordered, config)
            build_seconds = time.perf_counter() - start
            inventory = inspect_parquet(path, config, config.rows)
            decoded = pq.read_table(path).to_pydict()
            id_order = np.argsort(decoded["id"])
            for name in COLUMNS:
                if not np.array_equal(np.asarray(decoded[name])[id_order], arrays[name]):
                    raise AssertionError(f"layout changed complete records: {dataset}, {layout}, {name}")
            inventory.update({
                "dataset": dataset, "layout": layout, "build_seconds": build_seconds,
                "record_order_sha256": hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest(),
            })
            inventories[dataset, layout] = inventory
            points = list(zip(ordered["x"].tolist(), ordered["y"].tolist()))
            for query in queries:
                start = time.perf_counter_ns()
                costs = summarize(points, bounds(query))
                reference_seconds = (time.perf_counter_ns() - start) / 1e9
                ids = expectations[dataset, query["query_id"]]
                if len(costs.keys) != len(ids):
                    raise AssertionError("shared record reference differs from the independent mask")
                features = grid[query["query_id"], layout]
                if layout != "RANDOM" and costs.crossings > features["grid_crossings"]:
                    raise AssertionError("ordered-record subsequence increased the grid transition count")
                candidates, candidate_bytes, candidate_rows = metadata_model(inventory, query)
                matching = {position // config.row_group_rows for position in costs.keys}
                if not matching.issubset(candidates):
                    raise AssertionError("min/max model produced a false negative")
                observations.append({
                    "dataset": dataset, "workload": query["workload"], "layout": layout,
                    "query_id": query["query_id"],
                    "nominal_area_fraction": query["nominal_area_fraction"],
                    "actual_area_fraction": query["actual_area_fraction"],
                    "result_rows": len(ids), **features,
                    "record_crossings": int(costs.crossings), "record_local_runs": costs.local,
                    "record_span": costs.global_span, "record_reference_seconds": reference_seconds,
                    "candidate_row_groups": len(candidates), "matching_row_groups_oracle": len(matching),
                    "candidate_chunk_bytes_model": candidate_bytes, "candidate_rows_model": candidate_rows,
                    "file_bytes": inventory["bytes"], "total_row_groups": len(inventory["row_groups"]),
                })
            print(f"Prepared {dataset}/{layout}: {inventory['bytes']} bytes, "
                  f"{len(inventory['row_groups'])} row groups", flush=True)
    write_json(output / "datasets.json", metadata)
    write_json(output / "files.json", list(inventories.values()))
    write_csv(output / "features.csv", observations)
    return dataset_arrays, expectations, inventories, observations


def warm_native_files(output, config, inventories):
    for inventory in inventories.values():
        connection = connect(config)
        try:
            path = output / "parquet" / inventory["file"]
            connection.execute(
                f"SELECT SUM(id), SUM(value), SUM(x), SUM(y) FROM read_parquet({sql_literal(path)})"
            ).fetchall()
        finally:
            connection.close()


def execute(output, config, queries, arrays, expectations, inventories, observations):
    query_by_id = {query["query_id"]: query for query in queries}
    schedule = np.random.default_rng(SEEDS["schedule"]).permutation(len(observations))
    with gzip.open(output / "traces.jsonl.gz", "wt", encoding="utf-8") as traces, \
            gzip.open(output / "profiles.jsonl.gz", "wt", encoding="utf-8") as profiles:
        for position, index in enumerate(schedule, 1):
            row = observations[int(index)]
            dataset, layout, query_id = row["dataset"], row["layout"], row["query_id"]
            inventory = inventories[dataset, layout]
            measured, events, profile = traced_query(
                output / "parquet" / inventory["file"], query_by_id[query_id], arrays[dataset],
                expectations[dataset, query_id], config, output / "_profile.json", inventory,
            )
            row.update(measured)
            identity = {name: row[name] for name in ("dataset", "layout", "workload", "query_id")}
            traces.write(json.dumps({**identity, "events": events}) + "\n")
            profiles.write(json.dumps({**identity, "profile": profile}) + "\n")
            if position % 250 == 0:
                print(f"Traced {position}/{len(observations)} query/layout samples", flush=True)
    write_csv(output / "io_observations.csv", observations)
    warm_native_files(output, config, inventories)
    durations = [[] for _ in observations]
    with (output / "native_timings.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "dataset", "workload", "layout", "query_id", "repetition", "seconds", "result_rows",
        ])
        writer.writeheader()
        for repetition in range(config.repetitions):
            schedule = np.random.default_rng(SEEDS["schedule"] + repetition + 1).permutation(len(observations))
            for index in schedule:
                index = int(index)
                row = observations[index]
                dataset, layout, query_id = row["dataset"], row["layout"], row["query_id"]
                duration = native_query(
                    output / "parquet" / inventories[dataset, layout]["file"],
                    query_by_id[query_id], arrays[dataset], expectations[dataset, query_id], config,
                )
                durations[index].append(duration)
                writer.writerow({
                    **{name: row[name] for name in ("dataset", "workload", "layout", "query_id")},
                    "repetition": repetition + 1, "seconds": duration, "result_rows": row["result_rows"],
                })
            stream.flush()
            print(f"Completed native timing repetition {repetition + 1}/{config.repetitions}", flush=True)
    for row, values in zip(observations, durations):
        if len(values) != config.repetitions:
            raise AssertionError("a query/layout sample lacks timing repetitions")
        row.update({
            "native_seconds_median": float(np.median(values)),
            "native_seconds_min": min(values), "native_seconds_max": max(values),
        })
    write_csv(output / "observations.csv", observations)


def run(output, config):
    config.validate()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    write_json(output / "run.json", {
        "status": "in_progress", "started_utc": started, "config": asdict(config),
        "seeds": SEEDS, "datasets": DATASETS, "layouts": LAYOUTS, "area_fractions": AREAS,
        "expected_configuration_cells": 40,
        "expected_observations": 40 * config.queries_per_workload,
        "projection": ["id", "value"], "predicates": "half-open x/y ranges",
        "sql_semantics": "SELECT id,value with full fetchall; no LIMIT, COUNT substitution, or ORDER BY",
        "crossing_semantics": "endpoint-membership-v1",
        "metric_semantics": {
            "grid_crossings": "full-grid endpoint membership changes X; outside-to-outside counts 0",
            "record_crossings": "record-order endpoint membership changes",
            "grid_boundary_intersections": (
                "separate geometric diagnostic, not crossings: finite-boundary intersections; "
                "outside-through-outside contributes 2, corner tangency 0"
            ),
        },
    })
    env = environment(config)
    write_json(output / "environment.json", env)
    for name, digest in env["source_sha256"].items():
        target = output / "sources" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise AssertionError("source changed while recording experiment provenance")
    lock = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (output / "requirements-lock.txt").write_text(lock)
    preflight(output, config)
    queries = generate_queries(config)
    write_csv(output / "queries.csv", queries)
    arrays, expectations, inventories, observations = prepare(output, config, queries)
    execute(output, config, queries, arrays, expectations, inventories, observations)
    expected = {(dataset, f"W{i + 1}", layout) for dataset in DATASETS for i in range(5) for layout in LAYOUTS}
    counts = {cell: 0 for cell in expected}
    query_ids = {query["query_id"]: query["workload"] for query in queries}
    seen = set()
    for row in observations:
        counts[row["dataset"], row["workload"], row["layout"]] += 1
        identity = (row["dataset"], row["layout"], row["query_id"])
        if identity in seen or query_ids[row["query_id"]] != row["workload"]:
            raise AssertionError("duplicated or misassigned query/layout observation")
        seen.add(identity)
    if len(observations) != 40 * config.queries_per_workload or set(counts.values()) != {config.queries_per_workload}:
        raise AssertionError("the full 2 x 5 x 4 Cartesian matrix was not completed")
    status = json.loads((output / "run.json").read_text())
    status.update({
        "status": "measurements_complete",
        "configuration_cells": len(counts), "observations": len(observations),
        "native_query_executions": len(observations) * config.repetitions,
        "traced_query_executions": len(observations),
        "every_result_verified_against_numpy": True,
        "parquet_total_bytes": sum(item["bytes"] for item in inventories.values()),
    })
    write_json(output / "run.json", status)
    from parquet_layout_pilot.analyze import analyze_run
    analyze_run(output)
    status.update({"status": "complete", "completed_utc": datetime.now(timezone.utc).isoformat()})
    write_json(output / "run.json", status)
    print(f"Complete: {output}", flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="a new output directory; never overwritten")
    parser.add_argument("--rows", type=int, default=131072)
    parser.add_argument("--queries-per-workload", type=int, default=50)
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--row-group-rows", type=int, default=2048)
    args = parser.parse_args()
    run(args.output, Config(
        rows=args.rows, queries_per_workload=args.queries_per_workload,
        repetitions=args.repetitions, row_group_rows=args.row_group_rows,
    ))


if __name__ == "__main__":
    main()
