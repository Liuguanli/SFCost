"""Section 6.2 evaluation: packed-tree node reads versus node-read bounds.

Each dataset is mapped to rank space (ties broken by record id) and packed
into HC and ZC trees as in Lemma lem:rankspace_leaf: a level-t node holds
B**t consecutive records in curve order and stores their MBR. For every
range query we count the exact node reads A(Q) (root plus every non-root
node whose MBR meets Q) and compare them with

* U_pi(Q;k): Theorem thm:rankspace_cert with the exact answer count;
* U_pi(Q;K): the same with K from a 2^h x 2^h histogram (known before the query);
* U_pi(Q;H): U_pi(Q;K) with every K_R also capped by the histogram count of R
  (pre-query; Lemmas lem:rankspace_leaf and lem:bridge take any bound on |P & R|),
  and the answer nodes of Lemma lem:bridge also capped by the nodes that hold
  records of the cells meeting R. Cells are aligned blocks that the curve
  visits whole, so prefix sums of their counts in curve order give the key
  positions of their records, and these nodes are counted exactly;
* the all-position bound of Theorem thm:rankspace_strict;
* Qi-rate: log_B n + sqrt((w_x+w_y)/B) + k/B, i.e. Equation
  eq:rankspace_reference_rate with unit constants (not a proved bound);
* Qi-fit (computed by the summary): Qi-rate scaled by the smallest factor
  that covers the calibration queries, applied to held-out queries.

Only I/O (node reads) is measured; nothing is timed. Any violation of a
proved bound raises after the outputs are written.

Run from the repository root, e.g.
  sfc_crossings_lib/.venv/bin/python -m tools.eval_rankspace_bounds selfcheck
  sfc_crossings_lib/.venv/bin/python -m tools.eval_rankspace_bounds run \
      --datasets uniform skew osm tiger --n 1000000 --tag smoke_1m
"""

import argparse
import csv
import hashlib
import json
import math
import os
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from tools.rankspace_square_bound_poc import ALPHA, BETA, curve_keys, query_geometry
from tools.rankspace_worstcase_poc import require

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts" / "eval-rankspace"
T7 = Path("/Volumes/T7/Ubuntu_Datasets")
SYN = T7 / "RL_spatial_data" / "synthetic" / "dataset"
CURVES = ("HC", "ZC")
AREAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 2e-2)
ASPECTS = (1, 4, 16)
FANOUTS = (4, 16, 64, 102, 256)
HISTS = (4, 6, 8, 10, 12)
DEFAULT = {"B": 102, "area": 1e-4, "aspect": 1, "h": 10}
CELL_RECORDS = 16
SWEEP_POSITIONS = 256
GRID_POSITIONS = 12
FOLLOW_QUERIES = 100
SEED = 20261017
INF = 1 << 60


def default_hist(n):
    """Histogram bits unless varied: at least DEFAULT["h"], and at most CELL_RECORDS records per cell on average."""
    h = DEFAULT["h"]
    while n > CELL_RECORDS * 4 ** h:
        h += 1
    return h


# Same box as NYC_BBOX in tools/eval_parquet_layouts.py (lon min, lon max, lat min, lat max).
NYC_BBOX = (-74.30, -73.65, 40.48, 40.95)

# (records in file, path, (x column, y column)); x/y are column indexes of a
# headerless CSV, "tiger" for rectangle centres of the derived TIGER file, or
# "nyc" for the 2009 taxi pickups inside NYC_BBOX (12 monthly files, in order).
SOURCES = {
    "uniform": [(1_000_000, SYN / "data_1000000_2_uniform_1.csv", (0, 1)),
                (10_000_000, SYN / "data_10000000_2_uniform_1.csv", (0, 1)),
                (100_000_000, SYN / "data_100000000_2_uniform_1.csv", (0, 1))],
    "skew": [(10_000_000, SYN / "data_10000000_2_skewed_4.csv", (0, 1)),
             (100_000_000, SYN / "data_100000000_2_skewed_4.csv", (0, 1))],
    "osm": [(1_000_000, T7 / "sfc_bound" / "datasets" / "us_1000000_2_1.csv", (1, 0)),
            (20_000_000, T7 / "sfc_bound" / "datasets" / "us_20000000_2_1.csv", (1, 0)),
            (100_000_000, T7 / "sfc_bound" / "datasets" / "us_100000000_2_1.csv", (1, 0))],
    # AUS: the same OSM node export for Australia (Geofabrik extract of June 2024, 103,492,161 nodes).
    "aus": [(10_000_000, T7 / "RL_spatial_data" / "real" / "dataset" / "australia_10000000.csv", (1, 0)),
            (100_000_000, T7 / "sfc_bound" / "datasets" / "australia_100000000_2_1.csv", (1, 0))],
    "tiger": [(62_174_885, T7 / "tiger2006se" / "derived" / "tiger2006se_rects.parquet", "tiger")],
    "nyc": [(168_394_919, T7 / "yellow_taxi" / "2009", "nyc")],
}


# ---------------------------------------------------------------------------
# Data


def _read_source(path, columns):
    if columns == "nyc":
        import pyarrow.parquet as pq
        lons, lats = [], []
        for month in range(1, 13):
            table = pq.read_table(path / f"yellow_tripdata_2009-{month:02d}.parquet",
                                  columns=["Start_Lon", "Start_Lat"])
            lon = table["Start_Lon"].to_numpy(zero_copy_only=False).astype(np.float64)
            lat = table["Start_Lat"].to_numpy(zero_copy_only=False).astype(np.float64)
            keep = (np.isfinite(lon) & np.isfinite(lat) & (lon >= NYC_BBOX[0]) & (lon <= NYC_BBOX[1])
                    & (lat >= NYC_BBOX[2]) & (lat <= NYC_BBOX[3]))
            lons.append(lon[keep])
            lats.append(lat[keep])
        return np.concatenate(lons), np.concatenate(lats)
    if columns == "tiger":
        import pyarrow.parquet as pq
        table = pq.read_table(path, columns=["xmin", "ymin", "xmax", "ymax"])
        get = lambda name: table[name].to_numpy().astype(np.float64)
        return (get("xmin") + get("xmax")) / 2, (get("ymin") + get("ymax")) / 2
    import pyarrow as pa
    import pyarrow.csv as pacsv
    table = pacsv.read_csv(
        path, read_options=pacsv.ReadOptions(autogenerate_column_names=True, block_size=1 << 26),
        convert_options=pacsv.ConvertOptions(column_types={"f0": pa.float64(), "f1": pa.float64()}))
    cols = [table[f"f{i}"].to_numpy() for i in range(2)]
    return cols[columns[0]], cols[columns[1]]


def load_points(name, n, seed=SEED):
    """n records of a dataset: the smallest source file with >= n records, sampled if larger."""
    cache = OUT / "data" / f"{name}_{n}.npz"
    if cache.exists():
        data = np.load(cache, allow_pickle=False)
        return data["x"], data["y"], json.loads(str(data["meta"]))
    choices = [s for s in SOURCES[name] if s[0] >= n]
    require(choices, f"no source of {name} has {n} records")
    total, path, columns = choices[0]
    require(path.exists(), f"missing source file {path}")
    x, y = _read_source(path, columns)
    require(len(x) == total, f"{path}: expected {total} records, read {len(x)}")
    finite = np.isfinite(x) & np.isfinite(y)
    require(bool(finite.all()), f"{path}: non-finite coordinates")
    if total > n:
        index = np.sort(np.random.default_rng(seed).choice(total, n, replace=False))
        x, y = x[index], y[index]
    meta = {"dataset": name, "n": n, "source": str(path), "source_records": total,
            "sampled": total > n, "seed": seed}
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, x=x, y=y, meta=json.dumps(meta))
    return x, y, meta


class RankSpace:
    """Ranks with ties broken by record id; value ranges map to rank ranges."""

    def __init__(self, x, y):
        n = len(x)
        require(n >= 2, "expected at least two records")
        ids = np.arange(n, dtype=np.int64)
        self.n, self.bits = n, (n - 1).bit_length()
        self.rx, self.ry = np.empty(n, np.int64), np.empty(n, np.int64)
        ox, oy = np.lexsort((ids, x)), np.lexsort((ids, y))
        self.rx[ox], self.ry[oy] = ids, ids
        self.sx, self.sy = np.asarray(x)[ox], np.asarray(y)[oy]
        self.ry_by_rx = np.empty(n, np.int64)
        self.ry_by_rx[self.rx] = self.ry

    def map_queries(self, boxes):
        """Value boxes [a,b) x [c,d) -> rank rectangles (x1, y1, x2, y2)."""
        boxes = np.asarray(boxes, dtype=np.float64)
        return np.stack([np.searchsorted(self.sx, boxes[:, 0], "left"),
                         np.searchsorted(self.sy, boxes[:, 1], "left"),
                         np.searchsorted(self.sx, boxes[:, 2], "left"),
                         np.searchsorted(self.sy, boxes[:, 3], "left")], axis=1).astype(np.int64)

    def count(self, rect):
        """Exact k by slicing the permutation (reference for the traversal count)."""
        x1, y1, x2, y2 = (int(v) for v in rect)
        column = self.ry_by_rx[x1:min(x2, self.n)]
        return int(np.count_nonzero((column >= y1) & (column < y2)))


# ---------------------------------------------------------------------------
# Packed trees


class PackedTree:
    """Levels t=1..H-1 of the packed tree; the root (level H) is implicit."""

    def __init__(self, rank_space, curve, fanout):
        n, bits = rank_space.n, rank_space.bits
        require(fanout >= 2, "fanout must be at least 2")
        keys = curve_keys(bits, curve, rank_space.rx, rank_space.ry)
        order = np.argsort(keys, kind="stable")
        self.px = rank_space.rx[order].astype(np.int32)
        self.py = rank_space.ry[order].astype(np.int32)
        self.n, self.bits, self.curve, self.fanout = n, bits, curve, fanout
        self.levels = []
        prev = {"minx": self.px, "maxx": self.px, "miny": self.py, "maxy": self.py}
        capacity = 1
        while capacity * fanout < n:
            capacity *= fanout
            starts = np.arange(0, len(prev["minx"]), fanout)
            level = {"capacity": capacity,
                     "minx": np.minimum.reduceat(prev["minx"], starts),
                     "maxx": np.maximum.reduceat(prev["maxx"], starts),
                     "miny": np.minimum.reduceat(prev["miny"], starts),
                     "maxy": np.maximum.reduceat(prev["maxy"], starts)}
            count = len(level["minx"])
            require(count == -(-n // capacity), "unexpected node count")
            level["size"] = np.minimum(capacity, n - np.arange(count, dtype=np.int64) * capacity)
            self.levels.append(level)
            prev = level
        self.height = len(self.levels) + 1
        require(fanout ** self.height >= n > fanout ** (self.height - 1), "height differs from ceil(log_B n)")

    def info(self):
        return [(level["capacity"], len(level["minx"])) for level in self.levels]

    def stats(self):
        """Node counts and MBR area/perimeter sums per level, normalized by n^2 and n."""
        out = {"height": self.height, "levels": []}
        for t, level in enumerate(self.levels, start=1):
            wx = level["maxx"].astype(np.int64) - level["minx"] + 1
            wy = level["maxy"].astype(np.int64) - level["miny"] + 1
            out["levels"].append({
                "t": t, "capacity": level["capacity"], "nodes": len(wx),
                "area_sum": float((wx * wy).sum() / self.n ** 2),
                "perimeter_sum": float((2 * (wx + wy)).sum() / self.n),
                "mean_aspect": float(np.mean(np.maximum(wx, wy) / np.minimum(wx, wy)))})
        out["nodes"] = 1 + sum(level["nodes"] for level in out["levels"])
        return out

    def search(self, rect):
        """Exact reads per level (t=1..H-1) by top-down traversal, and the answer count k."""
        x1, y1, x2, y2 = (int(v) for v in rect)
        reads = [0] * len(self.levels)
        if not self.levels:
            inside = (self.px >= x1) & (self.px < x2) & (self.py >= y1) & (self.py < y2)
            return reads, int(inside.sum())
        cand = np.arange(len(self.levels[-1]["minx"]))
        offsets = np.arange(self.fanout)
        for t in range(len(self.levels) - 1, -1, -1):
            level = self.levels[t]
            hit = cand[(level["minx"][cand] < x2) & (level["maxx"][cand] >= x1)
                       & (level["miny"][cand] < y2) & (level["maxy"][cand] >= y1)]
            reads[t] = len(hit)
            if t:
                child = (hit[:, None] * self.fanout + offsets).ravel()
                cand = child[child < len(self.levels[t - 1]["minx"])]
        leaves = self.levels[0]
        full = ((leaves["minx"][hit] >= x1) & (leaves["maxx"][hit] < x2)
                & (leaves["miny"][hit] >= y1) & (leaves["maxy"][hit] < y2))
        k = int(leaves["size"][hit[full]].sum())
        part = hit[~full]
        if len(part):
            idx = (part[:, None] * self.fanout + offsets).ravel()
            idx = idx[idx < self.n]
            px, py = self.px[idx], self.py[idx]
            k += int(np.count_nonzero((px >= x1) & (px < x2) & (py >= y1) & (py < y2)))
        return reads, k

    def scan(self, rect):
        """Full-level scan (reference for search)."""
        x1, y1, x2, y2 = rect
        return [int(np.count_nonzero((lv["minx"] < x2) & (lv["maxx"] >= x1)
                                     & (lv["miny"] < y2) & (lv["maxy"] >= y1))) for lv in self.levels]


# ---------------------------------------------------------------------------
# Workloads (rank-space rectangles x1, y1, x2, y2; half-open)


def sides(n, area, aspect):
    wx = max(1, min(n, round(n * math.sqrt(area * aspect))))
    wy = max(1, min(n, round(n * math.sqrt(area / aspect))))
    return wx, wy


def sweep_queries(n, area, aspect, positions=SWEEP_POSITIONS):
    """x-sweep at the middle y, then y-sweep at the middle x."""
    wx, wy = sides(n, area, aspect)
    xs = np.unique(np.round(np.linspace(0, n - wx, positions)).astype(np.int64))
    ys = np.unique(np.round(np.linspace(0, n - wy, positions)).astype(np.int64))
    fx, fy = (n - wx) // 2, (n - wy) // 2
    rows = [(x, fy, x + wx, fy + wy, "x") for x in xs] + [(fx, y, fx + wx, y + wy, "y") for y in ys]
    return np.array([r[:4] for r in rows], dtype=np.int64), [r[4] for r in rows]


def grid_queries(n, areas=AREAS, aspects=ASPECTS, positions=GRID_POSITIONS):
    """Strided positions for every query size; returns rectangles and (area, aspect) labels."""
    rects, labels = [], []
    for area in areas:
        for aspect in aspects:
            wx, wy = sides(n, area, aspect)
            for x in np.round(np.linspace(0, n - wx, positions)).astype(np.int64):
                for y in np.round(np.linspace(0, n - wy, positions)).astype(np.int64):
                    rects.append((x, y, x + wx, y + wy))
                    labels.append((area, aspect))
    return np.array(rects, dtype=np.int64), labels


def follow_queries(rank_space, x, y, seed=SEED):
    """Data-following queries in value space, centred at sampled records, mapped to ranks.

    Sides are sqrt(area*aspect) and sqrt(area/aspect) of the data bounding box per axis.
    """
    rng = np.random.default_rng([seed, 7])
    span_x, span_y = float(x.max() - x.min()), float(y.max() - y.min())
    boxes, labels = [], []
    settings = [(area, 1) for area in AREAS] + [(DEFAULT["area"], r) for r in ASPECTS if r != 1]
    for area, aspect in settings:
        centres = rng.choice(len(x), FOLLOW_QUERIES, replace=False)
        half_x = span_x * math.sqrt(area * aspect) / 2
        half_y = span_y * math.sqrt(area / aspect) / 2
        for c in centres:
            boxes.append((x[c] - half_x, y[c] - half_y, x[c] + half_x, y[c] + half_y))
            labels.append((area, aspect))
    rects = rank_space.map_queries(boxes)
    require(bool(np.all((rects[:, 2] > rects[:, 0]) & (rects[:, 3] > rects[:, 1]))),
            "a data-following query is empty in rank space")
    return rects, labels


# ---------------------------------------------------------------------------
# Data-free certificate geometry (parallel, cached)


def _geometry_chunk(args):
    bits, curve, rects = args
    geometry = query_geometry(bits, curve, [tuple(int(v) for v in r) for r in rects])
    names = ("rx1", "ry1", "rx2", "ry2", "cl", "ext", "cut", "valid")
    return {name: geometry[name] for name in names}


def geometry_for(bits, curve, rects, workers=None):
    rects = np.ascontiguousarray(rects, dtype=np.int64)
    digest = hashlib.sha256(rects.tobytes()).hexdigest()[:16]
    cache = OUT / "geometry" / f"p{bits}_{curve}_{len(rects)}_{digest}.npz"
    if cache.exists():
        data = np.load(cache)
        return {name: data[name] for name in data.files}
    workers = workers or os.cpu_count()
    chunks = [rects[i::workers * 4] for i in range(workers * 4)]
    with get_context("spawn").Pool(workers) as pool:
        parts = pool.map(_geometry_chunk, [(bits, curve, c) for c in chunks if len(c)])
    out = {}
    for name in parts[0]:
        merged = np.empty((len(rects),) + parts[0][name].shape[1:], dtype=parts[0][name].dtype)
        live = [i for i, c in enumerate(chunks) if len(c)]
        for part, i in zip(parts, live):
            merged[i::workers * 4] = part[name]
        out[name] = merged
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **out)
    return out


# ---------------------------------------------------------------------------
# Bounds


def certificate_levels(geometry, rects, answers, records, info, hist=None, curve=None):
    """Per-level U_t of Equation eq:refined_bound for K = answers (k or a histogram bound).

    With a histogram, every K_R is also capped by the records in the histogram
    cells that meet R; Lemmas lem:rankspace_leaf and lem:bridge accept any upper
    bound on the records of R, so the result stays a bound. With its curve, the
    answer nodes of Lemma lem:bridge are also capped by the nodes that hold
    records of these cells (Histogram.held_nodes), another bound that joins the
    minimum.
    """
    wx = (rects[:, 2] - rects[:, 0])[:, None]
    wy = (rects[:, 3] - rects[:, 1])[:, None]
    rx = geometry["rx2"] - geometry["rx1"]
    ry = geometry["ry2"] - geometry["ry1"]
    k_r = np.minimum(np.minimum(records, np.minimum(rx, ry)),
                     np.asarray(answers, dtype=np.int64)[:, None] + rx - wx + ry - wy)
    if hist is not None:
        held = hist.count(geometry["rx1"], geometry["ry1"], geometry["rx2"], geometry["ry2"])
        k_r = np.minimum(k_r, held)
    valid = geometry["valid"]
    levels = []
    for capacity, nodes in info:
        full = np.where(valid, -(-k_r // capacity) + geometry["cut"], INF).min(1)
        bridge = np.where(valid, np.minimum(k_r, k_r // capacity + 2 * geometry["cl"])
                          + geometry["ext"], INF).min(1)
        levels.append(np.minimum(nodes, np.minimum(full, bridge)))
    if not levels:
        return np.zeros((len(rects), 0), dtype=np.int64)
    upper = np.stack(levels, axis=1)
    if hist is not None and curve is not None:
        _cap_answer_nodes(upper, geometry, k_r, held, info, hist, curve)
    return upper


def _cap_answer_nodes(upper, geometry, k_r, held, info, hist, curve):
    """Lower U_t (in place) with min{lem:bridge, held nodes} + E_pi(R) for every valid rounding R.

    The held nodes are at least ceil(held/capacity), so a rounding is evaluated
    only where that cannot already reach U_t; identical cell boxes share one count.
    """
    caps = np.array([capacity for capacity, _ in info], dtype=np.int64)
    ext, cl, s = geometry["ext"], geometry["cl"], hist.shift
    floor = -(-held[:, :, None] // caps) + ext[:, :, None]
    useful = geometry["valid"][:, :, None] & (floor < upper[:, None, :])
    queries, slots = np.nonzero(useful.any(2))
    # slots 2j and 2j+1 round to 2^j-aligned blocks; from j >= s on, R is a union of
    # pyramid blocks of 2^(j-s) cells per side, otherwise the cells that meet R count
    shift = np.maximum(slots // 2, s)
    boxes = np.stack([shift - s, geometry["rx1"][queries, slots] >> shift,
                      geometry["ry1"][queries, slots] >> shift,
                      -((-geometry["rx2"][queries, slots]) >> shift),
                      -((-geometry["ry2"][queries, slots]) >> shift)], axis=1)
    counted = {}
    for q, slot, box in zip(queries.tolist(), slots.tolist(), map(tuple, boxes.tolist())):
        if (q, box) not in counted:
            counted[(q, box)] = hist.held_nodes(curve, box[0], box[1:], caps)
        nodes = counted[(q, box)]
        k, runs, e = int(k_r[q, slot]), int(cl[q, slot]), int(ext[q, slot])
        for t in np.flatnonzero(useful[q, slot]).tolist():
            answer = min(k, k // int(caps[t]) + 2 * runs, nodes[t])
            if answer + e < upper[q, t]:
                upper[q, t] = answer + e


def all_position_bound(rects, answers, bits, curve, fanout, height):
    """Theorem thm:rankspace_strict for queries with sides w <= W."""
    wx, wy = rects[:, 2] - rects[:, 0], rects[:, 3] - rects[:, 1]
    big, small = np.maximum(wx, wy).astype(float), np.minimum(wx, wy)
    eta = 6 * (np.maximum(wx, wy) // (small + 2))
    k = np.asarray(answers, dtype=float)
    total = 1 + (height - 1) * (12 * bits + BETA[curve]) + np.zeros(len(rects))
    for t in range(1, height):
        total += np.minimum(k + eta, k / fanout ** t + ALPHA[curve] * np.sqrt(big / fanout ** t))
    return total


def qi_rate(rects, answers, records, fanout):
    wx, wy = rects[:, 2] - rects[:, 0], rects[:, 3] - rects[:, 1]
    return (math.log(records) / math.log(fanout) + np.sqrt((wx + wy) / fanout)
            + np.asarray(answers, dtype=float) / fanout)


class Histogram:
    """2^h x 2^h counts over [0,N)^2; K(R) sums the cells that meet R (>= k)."""

    def __init__(self, rank_space, h):
        bits = rank_space.bits
        self.bits, self.h, self.shift = bits, min(h, bits), bits - min(h, bits)
        side = 1 << self.h
        self.counts = np.bincount((rank_space.rx >> self.shift) * side + (rank_space.ry >> self.shift),
                                  minlength=side * side).reshape(side, side)
        self.prefix = np.zeros((side + 1, side + 1), dtype=np.int64)
        self.prefix[1:, 1:] = self.counts.cumsum(0).cumsum(1)
        self._starts, self._pyramid = {}, {}

    def count(self, x1, y1, x2, y2):
        """Records in the cells that meet [x1,x2) x [y1,y2) (elementwise; exact for aligned boxes)."""
        s = self.shift
        a, b = np.asarray(x1) >> s, np.asarray(y1) >> s
        c, d = -((-np.asarray(x2)) >> s), -((-np.asarray(y2)) >> s)
        p = self.prefix
        return p[c, d] - p[a, d] - p[c, b] + p[a, b]

    def bound(self, rects):
        return self.count(rects[:, 0], rects[:, 1], rects[:, 2], rects[:, 3])

    def starts(self, curve):
        """Key position of the first record of every cell when the records are sorted by curve key.

        A cell is an aligned block that the curve visits whole, so its records are
        consecutive in key order and follow those of the cells before it on the curve.
        """
        if curve not in self._starts:
            side = 1 << self.h
            cx, cy = np.meshgrid(np.arange(side, dtype=np.int64), np.arange(side, dtype=np.int64),
                                 indexing="ij")
            order = np.argsort(curve_keys(self.bits, curve, cx.ravel() << self.shift,
                                          cy.ravel() << self.shift), kind="stable")
            counts = self.counts.ravel()[order]
            start = np.empty(side * side, dtype=np.int64)
            start[order] = np.cumsum(counts) - counts
            self._starts[curve] = start.reshape(side, side)
        return self._starts[curve]

    def pyramid(self, curve):
        """Per g = 0..h, the first key position and the records of every aligned block of
        2^g x 2^g cells; the curve visits such a block whole, so it starts at its first cell."""
        if curve not in self._pyramid:
            levels = [(self.starts(curve), self.counts)]
            while levels[-1][0].shape[0] > 1:
                start, count = levels[-1]
                half = start.shape[0] // 2
                levels.append((start.reshape(half, 2, half, 2).min(axis=(1, 3)),
                               count.reshape(half, 2, half, 2).sum(axis=(1, 3))))
            self._pyramid[curve] = levels
        return self._pyramid[curve]

    def held_nodes(self, curve, level, box, capacities):
        """Per capacity, the nodes of that many consecutive records in key order that hold a
        record of the blocks [a,c) x [b,d) of pyramid level `level` (level 0: cells)."""
        start, count = self.pyramid(curve)[level]
        a, b, c, d = box
        start, count = start[a:c, b:d].ravel(), count[a:c, b:d].ravel()
        keep = count > 0
        if not keep.any():
            return [0] * len(capacities)
        # the blocks hold disjoint runs of key positions, so both ends sort alike
        first, last = np.sort(start[keep]), np.sort(start[keep] + count[keep] - 1)
        out = []
        for capacity in capacities:
            low, high = first // capacity, last // capacity
            out.append(int((high - low + 1).sum()) - int(np.count_nonzero(low[1:] == high[:-1])))
        return out


# ---------------------------------------------------------------------------
# Evaluation


def evaluate(tree, rank_space, geometry, rects, hists):
    """Per-query reads and bounds; returns columns and per-level arrays."""
    info = tree.info()
    reads = np.zeros((len(rects), len(info)), dtype=np.int64)
    answers = np.zeros(len(rects), dtype=np.int64)
    for i, rect in enumerate(rects):
        level_reads, k = tree.search(rect)
        reads[i], answers[i] = level_reads, k
    upper_k = certificate_levels(geometry, rects, answers, tree.n, info)
    cols = {"k": answers, "A": 1 + reads.sum(1), "A_leaf": reads[:, 0] if len(info) else answers * 0,
            "U_k": 1 + upper_k.sum(1)}
    violations = {"level_k": int(np.sum(reads > upper_k))}
    for h, hist in hists.items():
        big_k = hist.bound(rects)
        violations[f"hist_below_k_h{h}"] = int(np.sum(big_k < answers))
        upper = certificate_levels(geometry, rects, big_k, tree.n, info)
        violations[f"level_K_h{h}"] = int(np.sum(reads > upper))
        violations[f"K_below_k_h{h}"] = int(np.sum(upper < upper_k))
        upper_h = certificate_levels(geometry, rects, big_k, tree.n, info, hist=hist, curve=tree.curve)
        violations[f"level_H_h{h}"] = int(np.sum(reads > upper_h))
        violations[f"H_above_K_h{h}"] = int(np.sum(upper_h > upper))
        cols[f"K_h{h}"], cols[f"U_K_h{h}"], cols[f"U_H_h{h}"] = big_k, 1 + upper.sum(1), 1 + upper_h.sum(1)
    cols["allpos"] = all_position_bound(rects, answers, tree.bits, tree.curve, tree.fanout, tree.height)
    cols["qi_rate"] = qi_rate(rects, answers, tree.n, tree.fanout)
    violations["total_k"] = int(np.sum(cols["A"] > cols["U_k"]))
    violations["allpos"] = int(np.sum(cols["A"] > cols["allpos"] + 1e-9))
    return cols, reads, upper_k, violations


def _workloads(rank_space, x, y):
    n = rank_space.n
    sweep, axes = sweep_queries(n, DEFAULT["area"], DEFAULT["aspect"])
    grid, grid_labels = grid_queries(n)
    follow, follow_labels = follow_queries(rank_space, x, y)
    return {
        "sweep": (sweep, [{"axis": a, "area": DEFAULT["area"], "aspect": DEFAULT["aspect"]} for a in axes]),
        "grid": (grid, [{"axis": "", "area": a, "aspect": r} for a, r in grid_labels]),
        "follow": (follow, [{"axis": "", "area": a, "aspect": r} for a, r in follow_labels]),
    }


def run(datasets, n, tag, fanouts, hists, curves, workers):
    out_dir = OUT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    default_h = default_hist(n)
    summary = {"n": n, "fanouts": list(fanouts), "hists": list(hists), "curves": list(curves),
               "default": {**DEFAULT, "h": default_h}, "datasets": {}}
    if summary_path.exists():  # add datasets to an earlier run with the same settings
        old = json.loads(summary_path.read_text())
        require(all(old[key] == summary[key] for key in ("n", "fanouts", "hists", "curves", "default")),
                f"{summary_path} was written with other settings")
        summary["datasets"] = old["datasets"]
    total_violations = 0
    for name in datasets:
        x, y, meta = load_points(name, n)
        rank_space = RankSpace(x, y)
        workloads = _workloads(rank_space, x, y)
        hist = {h: Histogram(rank_space, h) for h in hists}
        entry = {"meta": meta, "bits": rank_space.bits, "trees": {}, "violations": {}}
        rows = []
        for curve in curves:
            geometry = {w: geometry_for(rank_space.bits, curve, rects, workers)
                        for w, (rects, _) in workloads.items()}
            for fanout in fanouts:
                tree = PackedTree(rank_space, curve, fanout)
                entry["trees"][f"{curve}_B{fanout}"] = tree.stats()
                for wname, (rects, labels) in workloads.items():
                    use = hist if fanout == DEFAULT["B"] else {default_h: hist[default_h]}
                    cols, reads, _, violations = evaluate(tree, rank_space, geometry[wname], rects, use)
                    entry["violations"][f"{curve}_B{fanout}_{wname}"] = violations
                    total_violations += sum(v for key, v in violations.items())
                    for i, rect in enumerate(rects):
                        row = {"dataset": name, "curve": curve, "B": fanout, "workload": wname,
                               "qid": i, **labels[i], "x1": int(rect[0]), "y1": int(rect[1]),
                               "x2": int(rect[2]), "y2": int(rect[3]),
                               "reads_by_level": " ".join(str(int(v)) for v in reads[i])}
                        for key, values in cols.items():
                            v = values[i]
                            row[key] = float(v) if isinstance(v, (float, np.floating)) else int(v)
                        rows.append(row)
                print(f"{name} {curve} B={fanout}: H={tree.height} done", flush=True)
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with open(out_dir / f"queries_{name}.csv", "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        summary["datasets"][name] = entry
        summary_path.write_text(json.dumps(summary, indent=1))
    require(total_violations == 0, f"{total_violations} violations; see {summary_path}")
    print(f"wrote {out_dir}; violations: 0")


# ---------------------------------------------------------------------------
# Self-check: traversal and counts against independent references


def selfcheck(seed=SEED):
    rng = np.random.default_rng(seed)
    checked = held_checked = 0
    for n in (2, 3, 100, 1000, 5000):
        x = rng.random(n)
        y = np.round(rng.random(n) ** 3, 2)  # many ties
        rank_space = RankSpace(x, y)
        require(np.array_equal(np.sort(rank_space.rx), np.arange(n)), "ranks are not a permutation")
        for curve in CURVES:
            for fanout in (2, 3, 4, 16):
                if fanout >= n and n > 2:
                    continue
                tree = PackedTree(rank_space, curve, fanout)
                rects = []
                for _ in range(200):
                    x1, y1 = rng.integers(0, n, 2)
                    x2, y2 = rng.integers(x1 + 1, n + 1), rng.integers(y1 + 1, n + 1)
                    rects.append((int(x1), int(y1), int(x2), int(y2)))
                rects = np.array(rects, dtype=np.int64)
                for rect in rects:
                    reads, k = tree.search(rect)
                    require(reads == tree.scan(rect), "traversal differs from the full-level scan")
                    require(k == rank_space.count(rect), "traversal k differs from the slice count")
                    checked += 1
                if tree.levels:
                    geometry = geometry_for(rank_space.bits, curve, rects, workers=2)
                    hists = {h: Histogram(rank_space, h) for h in (1, 3, 12)}
                    order = np.argsort(curve_keys(rank_space.bits, curve, rank_space.rx, rank_space.ry),
                                       kind="stable")
                    position = np.empty(n, dtype=np.int64)
                    position[order] = np.arange(n)
                    for hist in hists.values():
                        side = 1 << hist.h
                        cells = (rank_space.rx[order] >> hist.shift) * side + (rank_space.ry[order] >> hist.shift)
                        first = np.full(side * side, n, dtype=np.int64)
                        np.minimum.at(first, cells, np.arange(n))
                        live = hist.counts.ravel() > 0
                        require(np.array_equal(first[live], hist.starts(curve).ravel()[live]),
                                "histogram prefix sums differ from the key order")
                        for level in range(hist.h + 1):
                            g, top = hist.shift + level, side >> level
                            for _ in range(10):
                                a, b = rng.integers(0, top, 2)
                                c, d = rng.integers(a + 1, top + 1), rng.integers(b + 1, top + 1)
                                bx, by = rank_space.rx >> g, rank_space.ry >> g
                                inside = position[(bx >= a) & (bx < c) & (by >= b) & (by < d)]
                                want = [len(np.unique(inside // cap)) for cap in (1, 3, fanout)]
                                require(hist.held_nodes(curve, level, (a, b, c, d), (1, 3, fanout)) == want,
                                        "held nodes differ from the key order")
                                held_checked += 1
                    _, _, _, violations = evaluate(tree, rank_space, geometry, rects, hists)
                    require(sum(violations.values()) == 0, f"bound violation in self-check: {violations}")
        # value boxes map to rank boxes with the same answers
        boxes = np.sort(rng.random((50, 2, 2)), axis=1)
        boxes = np.stack([boxes[:, 0, 0], boxes[:, 0, 1], boxes[:, 1, 0], boxes[:, 1, 1]], axis=1)
        rects = rank_space.map_queries(boxes)
        for box, rect in zip(boxes, rects):
            direct = int(np.count_nonzero((x >= box[0]) & (x < box[2]) & (y >= box[1]) & (y < box[3])))
            require(direct == rank_space.count(rect), "value box and rank box answers differ")
    print(f"selfcheck ok: {checked} traversals, {held_checked} held-node counts")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selfcheck")
    r = sub.add_parser("run")
    r.add_argument("--datasets", nargs="+", default=["uniform", "skew", "osm", "tiger"])
    r.add_argument("--n", type=int, default=1_000_000)
    r.add_argument("--tag", default=None)
    r.add_argument("--fanouts", type=int, nargs="+", default=list(FANOUTS))
    r.add_argument("--hists", type=int, nargs="+", default=list(HISTS))
    r.add_argument("--curves", nargs="+", default=list(CURVES))
    r.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    if args.cmd == "selfcheck":
        selfcheck()
    else:
        require(DEFAULT["B"] in args.fanouts and default_hist(args.n) in args.hists,
                f"defaults must be included (B={DEFAULT['B']}, h={default_hist(args.n)})")
        run(args.datasets, args.n, args.tag or f"n{args.n}", args.fanouts, args.hists,
            args.curves, args.workers)


if __name__ == "__main__":
    main()
