"""Real SQL scans, Parquet metadata, and reads at the Python file boundary.

Run from the repository root:
    python examples/parquet_range_layout/demo.py --output /tmp/parquet-evidence
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import platform
import struct
import sys
import tempfile
import time
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import duckdb
import fsspec
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.hilbert_cost_2d_reference import hilbert_index_2d


QUERIES = {
    "strip": (1, 2, 1, 3),
    "tile": (0, 2, 2, 4),
    "corner": (0, 1, 3, 4),
    "outside": (4, 5, 0, 4),
}
PROJECTIONS = {
    "narrow": ["id", "value"],
    "wide": ["id", "value", "payload"],
}
LAYOUTS = ("x_major", "y_major", "z_order", "hilbert", "mixed")
NUMERIC = ("id", "x", "y", "value")


def rows(payload_size=4096):
    return [
        {"id": i, "x": i // 4, "y": i % 4, "value": 100 + i,
         "payload": bytes([i]) * payload_size}
        for i in range(16)
    ]


def matches(row, bounds):
    x0, x1, y0, y1 = bounds
    return x0 <= row["x"] < x1 and y0 <= row["y"] < y1


def order_rows(layout):
    source = rows()
    if layout == "mixed":
        return [source[i] for i in
                (0, 5, 10, 15, 3, 6, 9, 12, 1, 2, 4, 7, 8, 11, 13, 14)]
    keys = {
        "x_major": lambda r: (r["x"], r["y"]),
        "y_major": lambda r: (r["y"], r["x"]),
        "z_order": lambda r: sum(
            ((r["x"] >> b) & 1) << (2 * b)
            | ((r["y"] >> b) & 1) << (2 * b + 1) for b in range(2)),
        "hilbert": lambda r: hilbert_index_2d(2, r["x"], r["y"]),
    }
    return sorted(source, key=keys[layout])


def write_parquet(path, records, row_group_size=4, statistics=True):
    schema = pa.schema(
        [pa.field(name, pa.int64(), nullable=False) for name in NUMERIC]
        + [pa.field("payload", pa.binary(), nullable=False)]
    )
    pq.write_table(
        pa.Table.from_pylist(records, schema=schema), path,
        row_group_size=row_group_size, compression="NONE",
        use_dictionary=False, write_statistics=list(NUMERIC) if statistics else False,
        write_page_index=False, store_schema=False,
    )


def inspect_parquet(path):
    content = path.read_bytes()
    if content[:4] != b"PAR1" or content[-4:] != b"PAR1":
        raise ValueError(f"Invalid Parquet magic: {path}")
    footer_length = struct.unpack("<I", content[-8:-4])[0]
    parquet = pq.ParquetFile(path)
    groups = []
    for index in range(parquet.num_row_groups):
        metadata = parquet.metadata.row_group(index)
        records = parquet.read_row_group(index).to_pylist()
        columns = []
        for j in range(metadata.num_columns):
            column = metadata.column(j)
            statistics = column.statistics
            offset = column.data_page_offset
            if column.has_dictionary_page:
                offset = min(offset, column.dictionary_page_offset)
            columns.append({
                "name": column.path_in_schema, "offset": offset,
                "bytes": column.total_compressed_size,
                "end": offset + column.total_compressed_size,
                "compression": column.compression,
                "encodings": list(column.encodings),
                "min": statistics.min if statistics and statistics.has_min_max else None,
                "max": statistics.max if statistics and statistics.has_min_max else None,
                "null_count": statistics.null_count if statistics else None,
                "values": ([len(r["payload"]) for r in records]
                           if column.path_in_schema == "payload"
                           else [r[column.path_in_schema] for r in records]),
            })
        groups.append({"index": index, "rows": metadata.num_rows,
                       "ids": [r["id"] for r in records], "columns": columns})
    return {
        "name": path.name, "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "footer_start": len(content) - 8 - footer_length,
        "footer_metadata_bytes": footer_length,
        "footer_with_trailer_bytes": footer_length + 8,
        "row_groups": groups,
    }


class TracedFile(io.RawIOBase):
    def __init__(self, path, name, filesystem):
        super().__init__()
        self.inner = path.open("rb", buffering=0)
        self.name = name
        self.filesystem = filesystem

    def read(self, size=-1):
        start = self.inner.tell()
        data = self.inner.read(size)
        self.filesystem.events.append({
            "file": self.name, "phase": self.filesystem.phase,
            "offset": start, "requested": size, "returned": len(data),
        })
        return data

    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)

    def seek(self, offset, whence=0):
        return self.inner.seek(offset, whence)

    def tell(self):
        return self.inner.tell()

    def readable(self):
        return True

    def seekable(self):
        return True

    def close(self):
        self.inner.close()
        super().close()


class TraceFS(fsspec.AbstractFileSystem):
    protocol = "trace"
    cachable = False

    def __init__(self, allowed):
        super().__init__()
        self.allowed = allowed
        self.events = []
        self.phase = "setup"

    def target(self, path):
        name = self._strip_protocol(path)
        if name not in self.allowed:
            raise FileNotFoundError(f"Not an allowed demo file: {name}")
        return name, self.allowed[name]

    def info(self, path, **kwargs):
        name, target = self.target(path)
        return {"name": name, "size": target.stat().st_size, "type": "file"}

    def modified(self, path):
        _, target = self.target(path)
        return datetime.fromtimestamp(target.stat().st_mtime, timezone.utc)

    def _open(self, path, mode="rb", **kwargs):
        if mode != "rb":
            raise ValueError(f"Read-only demo filesystem: {mode}")
        name, target = self.target(path)
        return TracedFile(target, name, self)


def union_length(intervals):
    total, end = 0, 0
    for left, right in sorted(intervals):
        if left < 0 or right < left:
            raise ValueError(f"Invalid byte interval: {(left, right)}")
        total += max(0, right - max(left, end))
        end = max(end, right)
    return total


def read_summary(events):
    names = sorted({event["file"] for event in events})
    return {
        "read_calls": len(events),
        "returned_bytes": sum(event["returned"] for event in events),
        "unique_bytes": sum(union_length(
            (event["offset"], event["offset"] + event["returned"])
            for event in events if event["file"] == name
        ) for name in names),
    }


def possible(stat, low, high):
    if low >= high:
        return False
    if stat["min"] is None or stat["max"] is None:
        return True
    return stat["min"] < high and stat["max"] >= low


def model(files, bounds, projection, records):
    x0, x1, y0, y1 = bounds
    needed = set(projection) | {"x", "y"}
    candidates, actual, chunk_bytes, candidate_rows = [], [], 0, 0
    for file in files:
        for group in file["row_groups"]:
            name = f'{file["name"]}:rg{group["index"]}'
            stats = {column["name"]: column for column in group["columns"]}
            if possible(stats["x"], x0, x1) and possible(stats["y"], y0, y1):
                candidates.append(name)
                candidate_rows += group["rows"]
                chunk_bytes += sum(c["bytes"] for c in group["columns"]
                                   if c["name"] in needed)
            if any(matches({"x": i // 4, "y": i % 4}, bounds) for i in group["ids"]):
                actual.append(name)
    positions = [i for i, row in enumerate(records) if matches(row, bounds)]
    return {
        "candidate_groups": candidates, "matching_groups": actual,
        "false_positive_groups": sorted(set(candidates) - set(actual)),
        "candidate_rows": candidate_rows, "candidate_chunk_bytes": chunk_bytes,
        "required_columns": sorted(needed),
        "selected_positions": positions,
        "clusters": sum(i == 0 or p != positions[i - 1] + 1
                        for i, p in enumerate(positions)),
        "span": positions[-1] - positions[0] + 1 if positions else 0,
    }


def sql_literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def query_sql(bounds, projection, relation="readings"):
    x0, x1, y0, y1 = bounds
    return (f"SELECT {', '.join(projection)} FROM {relation} "
            f"WHERE x >= {x0} AND x < {x1} AND y >= {y0} AND y < {y1} ORDER BY id")


def profile_query(connection, filesystem, sql, phase, profile_path):
    filesystem.phase = phase
    connection.execute("PRAGMA enable_profiling='json'")
    connection.execute(f"SET profiling_output={sql_literal(profile_path)}")
    start = time.perf_counter()
    result = connection.execute(sql).fetchall()
    elapsed = time.perf_counter() - start
    connection.execute("PRAGMA disable_profiling")
    profile = json.loads(profile_path.read_text())
    profile_path.unlink()
    events = [event for event in filesystem.events if event["phase"] == phase]
    return result, {"elapsed_seconds": elapsed, "events": events,
                    **read_summary(events), "profile": profile}


def execute_case(paths, inventory, records, query, projection_name, imported=False):
    projection = PROJECTIONS[projection_name]
    bounds = QUERIES[query]
    filesystem = TraceFS({path.name: path for path in paths})
    sources = "[" + ", ".join(sql_literal("trace://" + p.name) for p in paths) + "]"
    sql = query_sql(bounds, projection)
    with tempfile.TemporaryDirectory(prefix="parquet-profile-") as temp:
        with duckdb.connect() as connection:
            connection.execute("SET threads=1")
            connection.register_filesystem(filesystem)
            settings = dict(connection.execute(
                "SELECT name, value FROM duckdb_settings() WHERE name IN "
                "('threads', 'enable_external_file_cache', 'parquet_metadata_cache', "
                "'disable_parquet_prefetching', 'prefetch_all_parquet_files', "
                "'enable_object_cache') ORDER BY name"
            ).fetchall())
            filesystem.phase = "bind"
            connection.execute(f"CREATE VIEW readings AS SELECT * FROM read_parquet({sources})")
            if imported:
                filesystem.phase = "import"
                connection.execute("CREATE TABLE imported AS SELECT * FROM readings")
                sql = query_sql(bounds, projection, "imported")
            actual, first = profile_query(
                connection, filesystem, sql, "query", Path(temp) / "first.json")
            repeated, repeat = profile_query(
                connection, filesystem, sql, "repeat", Path(temp) / "repeat.json")
            filesystem.phase = "explain"
            plan = connection.execute("EXPLAIN " + sql).fetchall()
    expected = [tuple(row[name] for name in projection)
                for row in sorted(records, key=lambda row: row["id"]) if matches(row, bounds)]
    if actual != expected or repeated != expected:
        raise AssertionError(f"SQL result mismatch: {paths}, {query}, {projection_name}")
    # Independently check the native reader path, not only the traced implementation.
    native_sources = "[" + ", ".join(sql_literal(path) for path in paths) + "]"
    with duckdb.connect() as native:
        native.execute(f"CREATE VIEW readings AS SELECT * FROM read_parquet({native_sources})")
        native_rows = native.execute(query_sql(bounds, projection)).fetchall()
        if native_rows != expected:
            raise AssertionError("Native Parquet reader and Python reference disagree")
    compact_result = []
    for result in actual:
        compact_result.append({
            name: ({"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
                   if isinstance(value, bytes) else value)
            for name, value in zip(projection, result)
        })
    binding = [e for e in filesystem.events if e["phase"] == "bind"]
    imports = [e for e in filesystem.events if e["phase"] == "import"]
    return {
        "files": [p.name for p in paths], "query": query,
        "bounds": list(bounds), "projection": projection_name,
        "relation": "imported" if imported else "external_view", "sql": sql,
        "settings": settings, "result": compact_result,
        "model_scope": ("source Parquet before import, not the imported-table scan"
                        if imported else "external Parquet scan"),
        "model": model([inventory[p.name] for p in paths], bounds, projection, records),
        "bind": {"events": binding, **read_summary(binding)},
        "import": {"events": imports, **read_summary(imports)},
        "first": first, "repeat": repeat,
        "bind_plus_first": read_summary(binding + first["events"]),
        "explain": {"plan": plan, "events": [e for e in filesystem.events
                                           if e["phase"] == "explain"]},
    }


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def svg_text(x, y, text, size=15):
    return (f'<text x="{x}" y="{y}" font-size="{size}" '
            f'font-family="Arial,sans-serif" fill="#17202a">{escape(str(text))}</text>')


def write_figures(output, inventory, cases):
    colors = ("#dbeafe", "#ffedd5", "#dcfce7", "#f3e8ff")
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="330" '
             'viewBox="0 0 1120 330" role="img">',
             '<title>Same sixteen records, different row-group membership</title>',
             '<rect width="1120" height="330" fill="white"/>',
             svg_text(15, 25, "Physical layout: each cell shows id / row group; outlined cells satisfy Q_strip.", 17)]
    for panel, layout in enumerate(LAYOUTS):
        left = 20 + panel * 220
        parts.append(svg_text(left, 60, layout, 18))
        groups = inventory[layout + ".parquet"]["row_groups"]
        membership = {i: g["index"] for g in groups for i in g["ids"]}
        for row in rows():
            x, y = left + row["x"] * 47, 85 + (3 - row["y"]) * 47
            group = membership[row["id"]]
            width = 3 if matches(row, QUERIES["strip"]) else 1
            parts.append(f'<rect x="{x}" y="{y}" width="44" height="44" '
                         f'fill="{colors[group]}" stroke="#17202a" stroke-width="{width}"/>')
            parts.append(svg_text(x + 4, y + 26, f'{row["id"]}/g{group}', 12))
        parts.append(svg_text(left, 295, "x: 0..3 right; y: 0..3 up", 13))
    parts.append("</svg>")
    (output / "layouts.svg").write_text("\n".join(parts))

    file = inventory["x_major.parquet"]
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="440" '
             'viewBox="0 0 1100 440" role="img">',
             '<title>Actual Parquet column-chunk offsets</title>',
             '<rect width="1100" height="440" fill="white"/>',
             svg_text(15, 25, "x_major.parquet: actual byte intervals [start,end); box widths are schematic.", 17),
             svg_text(15, 55, "PAR1 [0,4) -> RG0 -> RG1 -> RG2 -> RG3 -> footer -> length (4 B) -> PAR1 (4 B)")]
    for group in file["row_groups"]:
        top = 80 + group["index"] * 75
        parts.append(svg_text(15, top + 25, f'RG{group["index"]}', 17))
        for j, column in enumerate(group["columns"]):
            x = 85 + j * 200
            parts.append(f'<rect x="{x}" y="{top}" width="192" height="60" '
                         f'fill="{colors[group["index"]]}" stroke="#17202a"/>')
            parts.append(svg_text(x + 7, top + 23, f'{column["name"]}: {column["bytes"]} B'))
            parts.append(svg_text(x + 7, top + 46,
                                  f'[{column["offset"]},{column["end"]})', 13))
    parts.append(svg_text(15, 410,
                         f'Footer + trailer: [{file["footer_start"]},{file["bytes"]}) '
                         f'= {file["footer_with_trailer_bytes"]} B; total file = {file["bytes"]} B'))
    parts.append("</svg>")
    (output / "column-chunks.svg").write_text("\n".join(parts))

    events = cases["x_major.strip.narrow"]["first"]["events"]
    height = 140 + len(events) * 48
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="{height}" '
             f'viewBox="0 0 1100 {height}" role="img">',
             '<title>Measured read offsets for Q_strip, narrow projection</title>',
             f'<rect width="1100" height="{height}" fill="white"/>',
             svg_text(15, 25, "Actual file-interface reads: Q_strip, x_major, SELECT id,value (query phase only)", 17),
             svg_text(310, 60, "File offset (bytes, linear scale)", 14)]
    for i, event in enumerate(events):
        top = 95 + i * 48
        x = 310 + event["offset"] / file["bytes"] * 730
        width = event["returned"] / file["bytes"] * 730
        parts.append(svg_text(15, top + 15,
                              f'#{i + 1}: [{event["offset"]},{event["offset"] + event["returned"]})', 14))
        parts.append(f'<line x1="310" y1="{top + 10}" x2="1040" y2="{top + 10}" stroke="#ccc"/>')
        parts.append(f'<rect x="{x:.3f}" y="{top}" width="{width:.3f}" height="22" fill="#1d4ed8"/>')
    parts += [svg_text(310, height - 15, "0", 13),
              svg_text(1000, height - 15, file["bytes"], 13), "</svg>"]
    (output / "read-ranges.svg").write_text("\n".join(parts))


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    files_dir = output / "parquet"
    files_dir.mkdir(exist_ok=True)
    datasets = {layout: order_rows(layout) for layout in LAYOUTS}
    datasets.update({
        "x_major_no_stats": rows(), "x_major_rg8": rows(),
        "x_major_tiny": rows(16), "split_0": rows()[:8], "split_1": rows()[8:],
    })
    inventory = {}
    for name, records in datasets.items():
        path = files_dir / (name + ".parquet")
        write_parquet(path, records, row_group_size=8 if name == "x_major_rg8" else 4,
                      statistics=name != "x_major_no_stats")
        inventory[path.name] = inspect_parquet(path)
    cases = {}

    def add(name, files, records, query="strip", projection="narrow", imported=False):
        cases[name] = execute_case(
            [files_dir / (file + ".parquet") for file in files],
            inventory, records, query, projection, imported)

    for layout in LAYOUTS:
        for query in ("strip", "tile"):
            for projection in PROJECTIONS:
                add(f"{layout}.{query}.{projection}", [layout], datasets[layout], query, projection)
    add("mixed.corner.narrow", ["mixed"], datasets["mixed"], "corner")
    add("x_major.outside.narrow", ["x_major"], rows(), "outside")
    for name in ("x_major_no_stats", "x_major_rg8", "x_major_tiny"):
        add(f"{name}.strip.narrow", [name], datasets[name])
    add("split.strip.narrow", ["split_0", "split_1"], rows())
    add("imported.strip.narrow", ["x_major"], rows(), imported=True)
    report = {
        "provenance": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "python": platform.python_version(), "platform": platform.platform(),
            "duckdb": duckdb.__version__, "pyarrow": pa.__version__, "fsspec": fsspec.__version__,
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "hilbert_source_sha256": hashlib.sha256(
                (ROOT / "tools/hilbert_cost_2d_reference.py").read_bytes()).hexdigest(),
            "measurement_boundary": "Unbuffered Python file.read return bytes via DuckDB fsspec",
            "cache_scope": "Fresh connection per case; repeat in same connection; OS cache not cleared",
            "ordering": "bind, optional import, first SELECT, repeat SELECT, EXPLAIN",
            "timing_scope": "execute plus fetchall; diagnostic only, not a latency benchmark",
        },
        "queries": QUERIES, "files": inventory, "cases": cases,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    summary = [{
        "case": name, "result_rows": len(case["result"]),
        "candidate_groups": (len(case["model"]["candidate_groups"])
                             if case["relation"] == "external_view" else ""),
        "matching_groups": (len(case["model"]["matching_groups"])
                            if case["relation"] == "external_view" else ""),
        "clusters": case["model"]["clusters"], "span": case["model"]["span"],
        "candidate_chunk_bytes": (case["model"]["candidate_chunk_bytes"]
                                  if case["relation"] == "external_view" else ""),
        "bind_bytes": case["bind"]["returned_bytes"],
        "query_bytes": case["first"]["returned_bytes"],
        "unique_query_bytes": case["first"]["unique_bytes"],
        "query_read_calls": case["first"]["read_calls"],
        "repeat_bytes": case["repeat"]["returned_bytes"],
        "profile_total_bytes_read": case["first"]["profile"]["total_bytes_read"],
        "elapsed_seconds": case["first"]["elapsed_seconds"],
    } for name, case in cases.items()]
    write_csv(output / "summary.csv", summary)
    write_csv(output / "rows.csv", [
        {"file": name + ".parquet", "position": i, "id": row["id"],
         "x": row["x"], "y": row["y"], "value": row["value"], "payload_bytes": len(row["payload"])}
        for name, records in datasets.items() for i, row in enumerate(records)
    ])
    write_figures(output, inventory, cases)
    print(f"Wrote {len(inventory)} real Parquet files and {len(cases)} verified SQL cases to {output}")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True,
                        help="Output directory; regenerates only the demo's named artifacts")
    run(parser.parse_args().output.resolve())
