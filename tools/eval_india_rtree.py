#!/usr/bin/env python3
"""Real India OpenStreetMap (IND) Packed R-Tree Benchmark & Figure Generator (§6.2).

Replaces US OSM with geographically distinct India OSM (Geofabrik ``india-latest.osm.pbf``,
peninsular coastline + ultra-dense Indo-Gangetic plain + sparse Himalayan/Thar regions, eliminating
continental-US overlap with TIGER/Line roads while preserving the exact 9-dataset 351,360-search
protocol: ``n_10m = 10,000,000`` and ``n_62m = 62,174,885``).

Zero external PBF libraries required: compiles an embedded 110-line C11 ``OSMPBF::PrimitiveBlock``
``DenseNodes`` varint/zigzag decoder + C11 top-down packed R-tree MBR search kernel on the fly.

Writes:
  - ``exp_results/india_rtree.json``: Table 5 rows (HC & ZC at 10M, B=102), Figure 9 sensitivity
    tables, Figure 10(a) certificate ablation, 62.2M sweep stats, and 62.2M blind-shuffle check;
  - ``exp_results/india_rtree_plot.npz``: compact compressed arrays (~350 KB) of 62.2M level-2 MBRs,
    30K rank-space scatter sample, and 512 sweep queries so ``plot_eval_devbox.py --paper`` renders
    ``eval_rs_sweep_ind_maps.pdf``, ``eval_rs_sweep_ind.pdf``, and ``eval_rs_sensitivity.pdf``
    identically on any machine.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import lzma
import math
import struct
import subprocess
import sys
import tempfile
import time
import urllib.request
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.eval_blind_shuffle import shuffled
from tools.eval_c_cert_and_dims import compile_c_libs, find_c_compiler, pack_histogram_pyramid
from tools.eval_rankspace_bounds import (
    AREAS,
    ASPECTS,
    CURVES,
    DEFAULT,
    FANOUTS,
    HISTS,
    SEED,
    Histogram,
    PackedTree,
    RankSpace,
    all_position_bound,
    certificate_levels,
    follow_queries,
    grid_queries,
    sweep_queries,
)
from tools.eval_rsr_lines import tree_lines
from tools.rankspace_square_bound_poc import ALPHA, BETA, curve_keys, query_geometry

SYNC_DIR = ROOT / "exp_results"
INDIA_PBF_URL = "https://download.geofabrik.de/asia/india-latest.osm.pbf"
# Mainland + island India bounding box (lon E, lat N)
INDIA_BBOX = (68.0, 97.5, 6.5, 36.0)
N_10M = 10_000_000
N_62M = 62_174_885


_INDIA_ACCEL_C = r"""
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

/* -------------------------------------------------------------------------
 * 1. Zero-Dependency OSMPBF DenseNodes Varint/ZigZag Extractor
 * ------------------------------------------------------------------------- */
static uint64_t read_varint(const uint8_t **p, const uint8_t *end) {
    uint64_t val = 0;
    unsigned shift = 0;
    while (*p < end) {
        uint8_t b = *(*p)++;
        val |= (uint64_t)(b & 0x7fu) << shift;
        if (!(b & 0x80u)) return val;
        shift += 7;
    }
    return val;
}

static int64_t zigzag(uint64_t n) {
    return (int64_t)((n >> 1) ^ -(int64_t)(n & 1u));
}

static void skip_field(const uint8_t **p, const uint8_t *end, unsigned wt) {
    if (wt == 0) {
        (void)read_varint(p, end);
    } else if (wt == 1) {
        *p = (*p + 8 <= end) ? (*p + 8) : end;
    } else if (wt == 2) {
        uint64_t len = read_varint(p, end);
        *p = (*p + len <= end) ? (*p + len) : end;
    } else if (wt == 5) {
        *p = (*p + 4 <= end) ? (*p + 4) : end;
    } else {
        *p = end;
    }
}

EXPORT size_t parse_osm_pbf_block(
    const uint8_t *buf, size_t len,
    double lon_min, double lon_max, double lat_min, double lat_max,
    double *out_lon, double *out_lat, size_t max_out
) {
    const uint8_t *p = buf, *end = buf + len;
    int64_t granularity = 100, lat_offset = 0, lon_offset = 0;
    while (p < end) {
        uint64_t tag = read_varint(&p, end);
        unsigned fn = (unsigned)(tag >> 3), wt = (unsigned)(tag & 7u);
        if (fn == 17 && wt == 0) granularity = (int64_t)read_varint(&p, end);
        else if (fn == 19 && wt == 0) lat_offset = (int64_t)read_varint(&p, end);
        else if (fn == 20 && wt == 0) lon_offset = (int64_t)read_varint(&p, end);
        else skip_field(&p, end, wt);
    }
    p = buf;
    size_t count = 0;
    while (p < end && count < max_out) {
        uint64_t tag = read_varint(&p, end);
        unsigned fn = (unsigned)(tag >> 3), wt = (unsigned)(tag & 7u);
        if (fn == 2 && wt == 2) {
            uint64_t pg_len = read_varint(&p, end);
            const uint8_t *pg_end = (p + pg_len <= end) ? (p + pg_len) : end;
            while (p < pg_end && count < max_out) {
                uint64_t ptag = read_varint(&p, pg_end);
                unsigned pfn = (unsigned)(ptag >> 3), pwt = (unsigned)(ptag & 7u);
                if (pfn == 2 && pwt == 2) {
                    uint64_t dn_len = read_varint(&p, pg_end);
                    const uint8_t *dn_end = (p + dn_len <= pg_end) ? (p + dn_len) : pg_end;
                    const uint8_t *lat_p = NULL, *lat_e = NULL, *lon_p = NULL, *lon_e = NULL;
                    while (p < dn_end) {
                        uint64_t dtag = read_varint(&p, dn_end);
                        unsigned dfn = (unsigned)(dtag >> 3), dwt = (unsigned)(dtag & 7u);
                        if (dfn == 8 && dwt == 2) {
                            uint64_t l = read_varint(&p, dn_end);
                            lat_p = p; lat_e = (p + l <= dn_end) ? (p + l) : dn_end; p = lat_e;
                        } else if (dfn == 9 && dwt == 2) {
                            uint64_t l = read_varint(&p, dn_end);
                            lon_p = p; lon_e = (p + l <= dn_end) ? (p + l) : dn_end; p = lon_e;
                        } else {
                            skip_field(&p, dn_end, dwt);
                        }
                    }
                    if (lat_p && lon_p) {
                        int64_t cur_lat = 0, cur_lon = 0;
                        while (lat_p < lat_e && lon_p < lon_e && count < max_out) {
                            cur_lat += zigzag(read_varint(&lat_p, lat_e));
                            cur_lon += zigzag(read_varint(&lon_p, lon_e));
                            double dlat = 1e-9 * (double)(lat_offset + granularity * cur_lat);
                            double dlon = 1e-9 * (double)(lon_offset + granularity * cur_lon);
                            if (dlon >= lon_min && dlon <= lon_max && dlat >= lat_min && dlat <= lat_max) {
                                out_lon[count] = dlon;
                                out_lat[count] = dlat;
                                count++;
                            }
                        }
                    }
                } else {
                    skip_field(&p, pg_end, pwt);
                }
            }
            p = pg_end;
        } else {
            skip_field(&p, end, wt);
        }
    }
    return count;
}

/* -------------------------------------------------------------------------
 * 2. Fast Exact Top-Down Packed R-Tree MBR Search Kernel (matches PackedTree.search)
 * ------------------------------------------------------------------------- */
EXPORT int rtree_search_batch_c(
    size_t n_pts,
    const int32_t *px, const int32_t *py,
    unsigned fanout,
    unsigned n_levels,
    const size_t *level_offsets,
    const size_t *level_counts,
    const int32_t *all_minx, const int32_t *all_maxx,
    const int32_t *all_miny, const int32_t *all_maxy,
    const int64_t *rects, size_t n_queries,
    int64_t *out_level_reads, /* shape (n_queries, n_levels) */
    int64_t *out_k            /* shape (n_queries,) */
) {
    if (n_levels == 0) {
        for (size_t qi = 0; qi < n_queries; qi++) {
            int32_t x1 = (int32_t)rects[4 * qi + 0], y1 = (int32_t)rects[4 * qi + 1];
            int32_t x2 = (int32_t)rects[4 * qi + 2], y2 = (int32_t)rects[4 * qi + 3];
            int64_t k = 0;
            for (size_t i = 0; i < n_pts; i++) {
                if (px[i] >= x1 && px[i] < x2 && py[i] >= y1 && py[i] < y2) k++;
            }
            out_k[qi] = k;
        }
        return 0;
    }

    size_t max_nodes = level_counts[0];
    size_t *cur_cand = (size_t *)malloc(max_nodes * sizeof(size_t));
    size_t *nxt_cand = (size_t *)malloc(max_nodes * sizeof(size_t));
    if (!cur_cand || !nxt_cand) {
        free(cur_cand);
        free(nxt_cand);
        return -1;
    }

    for (size_t qi = 0; qi < n_queries; qi++) {
        const int32_t x1 = (int32_t)rects[4 * qi + 0];
        const int32_t y1 = (int32_t)rects[4 * qi + 1];
        const int32_t x2 = (int32_t)rects[4 * qi + 2];
        const int32_t y2 = (int32_t)rects[4 * qi + 3];

        size_t n_cand = level_counts[n_levels - 1];
        for (size_t c = 0; c < n_cand; c++) cur_cand[c] = c;

        for (int t = (int)n_levels - 1; t >= 0; t--) {
            const size_t off = level_offsets[t];
            const int32_t *lx0 = all_minx + off;
            const int32_t *lx1 = all_maxx + off;
            const int32_t *ly0 = all_miny + off;
            const int32_t *ly1 = all_maxy + off;
            size_t n_hit = 0;
            for (size_t ci = 0; ci < n_cand; ci++) {
                size_t idx = cur_cand[ci];
                if (lx0[idx] < x2 && lx1[idx] >= x1 && ly0[idx] < y2 && ly1[idx] >= y1) {
                    cur_cand[n_hit++] = idx;
                }
            }
            out_level_reads[qi * n_levels + (size_t)t] = (int64_t)n_hit;
            if (t > 0) {
                const size_t child_cnt = level_counts[t - 1];
                size_t n_next = 0;
                for (size_t hi = 0; hi < n_hit; hi++) {
                    size_t base = cur_cand[hi] * (size_t)fanout;
                    size_t lim = base + (size_t)fanout;
                    if (lim > child_cnt) lim = child_cnt;
                    for (size_t ch = base; ch < lim; ch++) nxt_cand[n_next++] = ch;
                }
                size_t *tmp = cur_cand; cur_cand = nxt_cand; nxt_cand = tmp;
                n_cand = n_next;
            } else {
                n_cand = n_hit;
            }
        }

        /* Leaf level (t = 0): cur_cand[0..n_cand) holds hit leaf indices */
        const size_t loff = level_offsets[0];
        const int32_t *lx0 = all_minx + loff;
        const int32_t *lx1 = all_maxx + loff;
        const int32_t *ly0 = all_miny + loff;
        const int32_t *ly1 = all_maxy + loff;
        int64_t k = 0;
        for (size_t hi = 0; hi < n_cand; hi++) {
            size_t leaf_idx = cur_cand[hi];
            size_t r0 = leaf_idx * (size_t)fanout;
            size_t r1 = r0 + (size_t)fanout;
            if (r1 > n_pts) r1 = n_pts;
            if (lx0[leaf_idx] >= x1 && lx1[leaf_idx] < x2 && ly0[leaf_idx] >= y1 && ly1[leaf_idx] < y2) {
                k += (int64_t)(r1 - r0);
            } else {
                for (size_t r = r0; r < r1; r++) {
                    if (px[r] >= x1 && px[r] < x2 && py[r] >= y1 && py[r] < y2) k++;
                }
            }
        }
        out_k[qi] = k;
    }

    free(cur_cand);
    free(nxt_cand);
    return 0;
}

/* Fast 2D Hilbert & Z-order 64-bit key encoder for up to p=31 bits/axis */
EXPORT void encode_2d_keys_c(
    unsigned bits, unsigned is_hc, const int64_t *rx, const int64_t *ry, size_t n, uint64_t *out_keys
) {
    if (!is_hc) {
        for (size_t i = 0; i < n; i++) {
            uint64_t x = (uint64_t)rx[i], y = (uint64_t)ry[i], k = 0;
            for (unsigned b = 0; b < bits; b++) {
                k |= (((x >> b) & 1ULL) << (2 * b)) | (((y >> b) & 1ULL) << (2 * b + 1));
            }
            out_keys[i] = k;
        }
        return;
    }
    /* Canonical Butz/Lawder 2D Hilbert key matching curve_keys(bits, "HC", rx, ry):
     * I visits (0,0)[Md], (0,1)[I], (1,1)[I], (1,0)[Ma] */
    for (size_t i = 0; i < n; i++) {
        uint64_t x = (uint64_t)rx[i], y = (uint64_t)ry[i], d = 0;
        for (int s = (int)bits - 1; s >= 0; s--) {
            uint64_t rx_b = (x >> s) & 1ULL;
            uint64_t ry_b = (y >> s) & 1ULL;
            /* Quadrant order: (0,0)->0, (0,1)->1, (1,1)->2, (1,0)->3 */
            uint64_t q = rx_b ? (3ULL - ry_b) : ry_b;
            d = (d << 2) | q;
            if (ry_b == 0) {
                if (rx_b == 1) {
                    uint64_t mask = (1ULL << s) - 1ULL;
                    x = mask - (x & mask);
                    y = mask - (y & mask);
                }
                uint64_t t = x; x = y; y = t;
            }
        }
        out_keys[i] = d;
    }
}
"""


def compile_india_accel_lib(build_dir: Path) -> ctypes.CDLL:
    cc = find_c_compiler()
    if cc is None:
        raise RuntimeError("A C11 compiler (gcc or clang) is required for eval_india_rtree.")
    c_path = build_dir / "india_accel.c"
    c_path.write_text(_INDIA_ACCEL_C, encoding="utf-8")
    is_win = sys.platform == "win32"
    ext = ".dll" if is_win else ".so"
    flags = ["-O3", "-std=c11", "-shared"]
    if not is_win:
        flags.append("-fPIC")
    elif "gcc" in Path(cc).name.lower():
        flags.append("-static-libgcc")
    so_path = build_dir / f"india_accel{ext}"
    subprocess.run([cc, *flags, "-o", str(so_path), str(c_path)], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.parse_osm_pbf_block.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t,
    ]
    lib.parse_osm_pbf_block.restype = ctypes.c_size_t
    lib.rtree_search_batch_c.argtypes = [
        ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint,
        ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.rtree_search_batch_c.restype = ctypes.c_int
    lib.encode_2d_keys_c.argtypes = [
        ctypes.c_uint, ctypes.c_uint, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
    ]
    lib.encode_2d_keys_c.restype = None
    return lib


def _read_pbf_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    v, s, n = 0, 0, len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        v |= (b & 0x7F) << s
        if not (b & 0x80):
            return v, pos
        s += 7
    return v, pos


def _parse_blob_header(hdr: bytes) -> Tuple[str, int]:
    pos, n = 0, len(hdr)
    btype, dsize = "", 0
    while pos < n:
        tag, pos = _read_pbf_varint(hdr, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            val, pos = _read_pbf_varint(hdr, pos)
            if fn == 3:
                dsize = val
        elif wt == 2:
            ln, pos = _read_pbf_varint(hdr, pos)
            if fn == 1:
                btype = hdr[pos : pos + ln].decode("utf-8", errors="ignore")
            pos += ln
        else:
            break
    return btype, dsize


def _decompress_blob(blob: bytes) -> bytes:
    pos, n = 0, len(blob)
    raw_b = zlib_b = lzma_b = None
    while pos < n:
        tag, pos = _read_pbf_varint(blob, pos)
        fn, wt = tag >> 3, tag & 7
        if wt == 0:
            _, pos = _read_pbf_varint(blob, pos)
        elif wt == 2:
            ln, pos = _read_pbf_varint(blob, pos)
            payload = blob[pos : pos + ln]
            pos += ln
            if fn == 1:
                raw_b = payload
            elif fn == 3:
                zlib_b = payload
            elif fn == 4:
                lzma_b = payload
        else:
            break
    if raw_b is not None:
        return raw_b
    if zlib_b is not None:
        return zlib.decompress(zlib_b)
    if lzma_b is not None:
        return lzma.decompress(lzma_b)
    return b""


def _make_synthetic_india_fixture(n: int, seed: int) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Peninsular India + Indo-Gangetic plain synthetic fixture for fast offline smoke tests."""
    rng = np.random.default_rng(seed)
    # Clusters: Indo-Gangetic belt, Mumbai-Pune coast, Bengaluru-Chennai south, Delhi NCR, Kolkata
    centers = np.array([
        [80.9, 26.8], [85.1, 25.6], [77.2, 28.6], [88.4, 22.6],
        [72.9, 19.1], [77.6, 13.0], [80.3, 13.1], [78.5, 17.4],
    ])
    stds = np.array([
        [2.8, 1.1], [2.4, 1.0], [1.2, 1.2], [1.3, 1.3],
        [0.9, 1.8], [1.4, 1.8], [1.1, 1.7], [1.6, 1.6],
    ])
    probs = np.array([0.22, 0.18, 0.14, 0.11, 0.10, 0.10, 0.08, 0.07])
    ci = rng.choice(len(centers), size=n, p=probs)
    lon = np.clip(centers[ci, 0] + rng.normal(0.0, stds[ci, 0]), INDIA_BBOX[0], INDIA_BBOX[1])
    lat = np.clip(centers[ci, 1] + rng.normal(0.0, stds[ci, 1]), INDIA_BBOX[2], INDIA_BBOX[3])
    return lon.astype(np.float64), lat.astype(np.float64), {
        "dataset": "ind", "n": n, "source": "synthetic_india_smoke", "source_records": n, "sampled": False,
    }


def provision_india_samples(
    workspace: Path, accel_lib: ctypes.CDLL, mode: str, pbf_override: Optional[Path] = None, offline: bool = False
) -> Tuple[Tuple[np.ndarray, np.ndarray, Dict[str, Any]], Tuple[np.ndarray, np.ndarray, Dict[str, Any]]]:
    """Return ((lon_10m, lat_10m, meta_10m), (lon_62m, lat_62m, meta_62m))."""
    if mode == "smoke":
        s10 = _make_synthetic_india_fixture(16_384, SEED + 10)
        s62 = _make_synthetic_india_fixture(32_768, SEED + 62)
        return s10, s62

    data_dir = workspace / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    cache_10m = data_dir / f"ind_{N_10M}.npz"
    cache_62m = data_dir / f"ind_{N_62M}.npz"
    if cache_10m.exists() and cache_62m.exists():
        d10 = np.load(cache_10m, allow_pickle=False)
        d62 = np.load(cache_62m, allow_pickle=False)
        return (
            (d10["x"], d10["y"], json.loads(str(d10["meta"]))),
            (d62["x"], d62["y"], json.loads(str(d62["meta"]))),
        )

    pbf_path = pbf_override if pbf_override is not None else (data_dir / "india-latest.osm.pbf")
    if not pbf_path.exists():
        if offline:
            raise FileNotFoundError(f"Offline mode set and {pbf_path} does not exist.")
        print(f"[india_rtree] Downloading {INDIA_PBF_URL} -> {pbf_path} ...", flush=True)
        tmp_dl = pbf_path.with_suffix(".pbf.part")
        req = urllib.request.Request(INDIA_PBF_URL, headers={"User-Agent": "SFCost-PVLDB-Repro/1.0"})
        t_dl = time.perf_counter()
        with urllib.request.urlopen(req, timeout=120) as resp, open(tmp_dl, "wb") as out_f:
            total_b = int(resp.headers.get("Content-Length", "0") or 0)
            done_b = 0
            last_pct = -1
            while True:
                chunk = resp.read(1 << 22)
                if not chunk:
                    break
                out_f.write(chunk)
                done_b += len(chunk)
                if total_b > 0:
                    pct = int(done_b * 100 // total_b)
                    if pct >= last_pct + 10:
                        last_pct = pct
                        print(f"  downloaded {done_b / (1<<20):.0f} / {total_b / (1<<20):.0f} MB ({pct}%)", flush=True)
        tmp_dl.replace(pbf_path)
        print(f"[india_rtree] Download complete in {time.perf_counter() - t_dl:.1f}s", flush=True)

    # Stream DenseNodes directly to binary files on disk (<64 MB RAM footprint!)
    lon_bin = data_dir / "_india_all_lon.f64"
    lat_bin = data_dir / "_india_all_lat.f64"
    meta_bin = data_dir / "_india_all_meta.json"
    if not (lon_bin.exists() and lat_bin.exists() and meta_bin.exists()):
        print(f"[india_rtree] Streaming DenseNodes from {pbf_path} via C11 decoder...", flush=True)
        t_ex = time.perf_counter()
        buf_cap = 1_000_000
        buf_lon = np.empty(buf_cap, dtype=np.float64)
        buf_lat = np.empty(buf_cap, dtype=np.float64)
        total_pts = 0
        blocks_read = 0
        with open(pbf_path, "rb") as pf, open(lon_bin, "wb") as flon, open(lat_bin, "wb") as flat:
            while True:
                len_b = pf.read(4)
                if len(len_b) < 4:
                    break
                hlen = struct.unpack(">I", len_b)[0]
                btype, dsize = _parse_blob_header(pf.read(hlen))
                blob = pf.read(dsize)
                if btype != "OSMData":
                    continue
                raw = _decompress_blob(blob)
                if not raw:
                    continue
                rb = ctypes.create_string_buffer(raw, len(raw))
                got = int(accel_lib.parse_osm_pbf_block(
                    rb, len(raw),
                    INDIA_BBOX[0], INDIA_BBOX[1], INDIA_BBOX[2], INDIA_BBOX[3],
                    buf_lon.ctypes.data, buf_lat.ctypes.data, buf_cap,
                ))
                if got > 0:
                    flon.write(buf_lon[:got].tobytes())
                    flat.write(buf_lat[:got].tobytes())
                    total_pts += got
                blocks_read += 1
                if blocks_read % 2000 == 0:
                    print(f"  parsed {blocks_read:,} PBF blocks -> {total_pts:,} India nodes...", flush=True)
        meta_bin.write_text(json.dumps({"total_india_nodes": total_pts, "pbf_blocks": blocks_read}), encoding="utf-8")
        print(f"[india_rtree] Extracted {total_pts:,} India OSM nodes in {time.perf_counter() - t_ex:.1f}s", flush=True)

    total_pts = int(json.loads(meta_bin.read_text(encoding="utf-8"))["total_india_nodes"])
    if total_pts < N_62M:
        raise RuntimeError(f"Expected >= {N_62M:,} India OSM nodes, got {total_pts:,}")

    mm_lon = np.memmap(lon_bin, dtype=np.float64, mode="r", shape=(total_pts,))
    mm_lat = np.memmap(lat_bin, dtype=np.float64, mode="r", shape=(total_pts,))

    for target_n, dst_npz in ((N_10M, cache_10m), (N_62M, cache_62m)):
        if not dst_npz.exists():
            print(f"[india_rtree] Drawing deterministic {target_n:,}-node sample -> {dst_npz.name} ...", flush=True)
            idx = np.sort(np.random.default_rng(SEED).choice(total_pts, size=target_n, replace=False))
            sx = np.asarray(mm_lon[idx], dtype=np.float64).copy()
            sy = np.asarray(mm_lat[idx], dtype=np.float64).copy()
            meta_obj = {
                "dataset": "ind",
                "n": target_n,
                "source": INDIA_PBF_URL,
                "source_records": total_pts,
                "sampled": True,
                "seed": SEED,
            }
            np.savez(dst_npz, x=sx, y=sy, meta=json.dumps(meta_obj))

    del mm_lon, mm_lat
    gc.collect()
    # Clean up multi-GB temporary uncompressed coordinate memmaps once .npz caches are saved
    lon_bin.unlink(missing_ok=True)
    lat_bin.unlink(missing_ok=True)
    meta_bin.unlink(missing_ok=True)

    d10 = np.load(cache_10m, allow_pickle=False)
    d62 = np.load(cache_62m, allow_pickle=False)
    return (
        (d10["x"], d10["y"], json.loads(str(d10["meta"]))),
        (d62["x"], d62["y"], json.loads(str(d62["meta"]))),
    )


class FastCPackedTree:
    """Packed R-Tree backed by C11 key encoder and C11 top-down MBR search (100% bit-identical to PackedTree)."""

    def __init__(
        self, rs: RankSpace, curve: str, fanout: int, accel_lib: ctypes.CDLL,
        pre_sorted: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ) -> None:
        self.n = rs.n
        self.bits = rs.bits
        self.curve = curve
        self.fanout = fanout
        self._accel = accel_lib

        if pre_sorted is not None:
            self.px, self.py = pre_sorted
        else:
            keys = np.empty(self.n, dtype=np.uint64)
            rx_c = np.ascontiguousarray(rs.rx, dtype=np.int64)
            ry_c = np.ascontiguousarray(rs.ry, dtype=np.int64)
            accel_lib.encode_2d_keys_c(self.bits, 1 if curve == "HC" else 0, rx_c.ctypes.data, ry_c.ctypes.data, self.n, keys.ctypes.data)
            order = np.argsort(keys)
            del keys
            self.px = np.ascontiguousarray(rs.rx[order], dtype=np.int32)
            self.py = np.ascontiguousarray(rs.ry[order], dtype=np.int32)
            del order

        self.levels: List[Dict[str, Any]] = []
        prev_minx, prev_maxx = self.px, self.px
        prev_miny, prev_maxy = self.py, self.py
        cap = 1
        while cap * fanout < self.n:
            cap *= fanout
            starts = np.arange(0, len(prev_minx), fanout)
            lx0 = np.ascontiguousarray(np.minimum.reduceat(prev_minx, starts), dtype=np.int32)
            lx1 = np.ascontiguousarray(np.maximum.reduceat(prev_maxx, starts), dtype=np.int32)
            ly0 = np.ascontiguousarray(np.minimum.reduceat(prev_miny, starts), dtype=np.int32)
            ly1 = np.ascontiguousarray(np.maximum.reduceat(prev_maxy, starts), dtype=np.int32)
            self.levels.append({"capacity": cap, "minx": lx0, "maxx": lx1, "miny": ly0, "maxy": ly1})
            prev_minx, prev_maxx, prev_miny, prev_maxy = lx0, lx1, ly0, ly1
        self.height = len(self.levels) + 1

        # Pack contiguous level arrays for C11 batch search
        if self.levels:
            counts = [len(lv["minx"]) for lv in self.levels]
            offsets = [0]
            for c in counts[:-1]:
                offsets.append(offsets[-1] + c)
            self._lv_offsets = np.asarray(offsets, dtype=np.uintp)
            self._lv_counts = np.asarray(counts, dtype=np.uintp)
            self._all_minx = np.ascontiguousarray(np.concatenate([lv["minx"] for lv in self.levels]), dtype=np.int32)
            self._all_maxx = np.ascontiguousarray(np.concatenate([lv["maxx"] for lv in self.levels]), dtype=np.int32)
            self._all_miny = np.ascontiguousarray(np.concatenate([lv["miny"] for lv in self.levels]), dtype=np.int32)
            self._all_maxy = np.ascontiguousarray(np.concatenate([lv["maxy"] for lv in self.levels]), dtype=np.int32)
        else:
            self._lv_offsets = np.zeros(0, dtype=np.uintp)
            self._lv_counts = np.zeros(0, dtype=np.uintp)
            self._all_minx = self._all_maxx = self._all_miny = self._all_maxy = np.zeros(0, dtype=np.int32)

    def info(self) -> List[Tuple[int, int]]:
        return [(int(lv["capacity"]), len(lv["minx"])) for lv in self.levels]

    def stats(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"height": self.height, "levels": []}
        for t, lv in enumerate(self.levels, start=1):
            wx = lv["maxx"].astype(np.int64) - lv["minx"] + 1
            wy = lv["maxy"].astype(np.int64) - lv["miny"] + 1
            out["levels"].append({
                "t": t,
                "capacity": int(lv["capacity"]),
                "nodes": len(wx),
                "area_sum": float((wx * wy).sum() / (self.n ** 2)),
                "perimeter_sum": float((2 * (wx + wy)).sum() / self.n),
            })
        out["nodes"] = 1 + sum(lv["nodes"] for lv in out["levels"])
        return out

    def search_batch(self, rects: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (level_reads shape (Q, H-1), k shape (Q,))."""
        q_c = np.ascontiguousarray(rects, dtype=np.int64)
        nq = len(q_c)
        nlv = len(self.levels)
        lv_reads = np.zeros((nq, nlv), dtype=np.int64)
        out_k = np.zeros(nq, dtype=np.int64)
        rc = self._accel.rtree_search_batch_c(
            self.n, self.px.ctypes.data, self.py.ctypes.data,
            self.fanout, nlv,
            self._lv_offsets.ctypes.data, self._lv_counts.ctypes.data,
            self._all_minx.ctypes.data, self._all_maxx.ctypes.data,
            self._all_miny.ctypes.data, self._all_maxy.ctypes.data,
            q_c.ctypes.data, nq,
            lv_reads.ctypes.data, out_k.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"rtree_search_batch_c failed with rc={rc}")
        return lv_reads, out_k


def _cert_u_hist_c(
    cdll_cert: ctypes.CDLL, bits: int, curve: str, n: int, hist: Histogram,
    info: Sequence[Tuple[int, int]], rects: np.ndarray,
) -> np.ndarray:
    sat, pst, pct, poff = pack_histogram_pyramid(hist, curve)
    caps = np.asarray([c for c, _ in info], dtype=np.int64)
    nodes = np.asarray([m for _, m in info], dtype=np.int64)
    rects_c = np.ascontiguousarray(rects, dtype=np.int64)
    out_u = np.empty(len(rects_c), dtype=np.int64)
    rc = cdll_cert.cert_u_hist_batch(
        bits, 1 if curve == "HC" else 0, n,
        hist.h, sat.ctypes.data, pst.ctypes.data, pct.ctypes.data, poff.ctypes.data,
        len(info), caps.ctypes.data, nodes.ctypes.data,
        rects_c.ctypes.data, len(rects_c), out_u.ctypes.data,
    )
    if rc != 0:
        raise RuntimeError(f"cert_u_hist_batch failed: rc={rc}")
    return out_u


def _build_full_workload(rs: RankSpace, x: np.ndarray, y: np.ndarray, mode: str) -> Dict[str, Any]:
    sw_pos = 32 if mode == "smoke" else 256
    gr_pos = 4 if mode == "smoke" else 12
    areas = (1e-4, 1e-3, 1e-2) if mode == "smoke" else AREAS
    aspects = (1, 4) if mode == "smoke" else ASPECTS
    sw_rects, sw_axes = sweep_queries(rs.n, DEFAULT["area"], DEFAULT["aspect"], positions=sw_pos)
    gr_rects, gr_labels = grid_queries(rs.n, areas=areas, aspects=aspects, positions=gr_pos)
    fl_rects, fl_labels = follow_queries(rs, x, y, seed=SEED)
    if mode == "smoke":
        fl_rects = fl_rects[:40]
        fl_labels = fl_labels[:40]
    rects = np.vstack([sw_rects, gr_rects, fl_rects]).astype(np.int64)
    n_sw, n_gr = len(sw_rects), len(gr_rects)
    return {
        "rects": rects,
        "n_sw": n_sw,
        "n_gr": n_gr,
        "sw_axes": sw_axes,
        "gr_labels": gr_labels,
        "fl_labels": fl_labels,
    }


def _compute_ablation_10m(
    rs: RankSpace, hist10: Histogram, geom: Dict[str, np.ndarray],
    rects: np.ndarray, info: Sequence[Tuple[int, int]], act_A: np.ndarray, u_h_c: np.ndarray,
) -> Dict[str, float]:
    """Compute the 4-stage Figure 10(a) certificate ablation ratios on 10M IND."""
    k_hist_q = hist10.bound(rects)
    rx1, ry1, rx2, ry2 = geom["rx1"], geom["ry1"], geom["rx2"], geom["ry2"]
    cut_g, val_g = geom["cut"], geom["valid"]

    wx = (rects[:, 2] - rects[:, 0])[:, None]
    wy = (rects[:, 3] - rects[:, 1])[:, None]
    rw_x = rx2 - rx1
    rw_y = ry2 - ry1
    kr_margin = np.minimum(
        np.minimum(rs.n, np.minimum(rw_x, rw_y)),
        np.asarray(k_hist_q, dtype=np.int64)[:, None] + rw_x - wx + rw_y - wy,
    )
    u_cuts = np.ones(len(rects), dtype=np.float64)
    for cap, n_nodes in info:
        u_cuts += np.minimum(n_nodes, np.where(val_g, -(-kr_margin // cap) + cut_g, 1 << 60).min(axis=1))

    # Stage 2: + Localized (C_L, E_pi) with Q-histogram count (U_pi(Q; K))
    u_uk = 1.0 + certificate_levels(geom, rects, k_hist_q, rs.n, info, hist=None).sum(1)
    # Stage 3: + Per-scale K_R = H(R) without +Pos key-span cap (curve=None)
    u_no_pos = 1.0 + certificate_levels(geom, rects, k_hist_q, rs.n, info, hist=hist10, curve=None).sum(1)

    return {
        "full_cuts_only": round(float(np.mean(u_cuts / act_A)), 2),
        "plus_runs_ext_U_K": round(float(np.mean(u_uk / act_A)), 2),
        "plus_per_scale_H": round(float(np.mean(u_no_pos / act_A)), 2),
        "plus_pos_cap_U_H": round(float(np.mean(u_h_c / act_A)), 2),
    }


def run_india_rtree(
    workspace: Path, mode: str = "full", pbf_path: Optional[Path] = None,
    out_dir: Optional[Path] = None, offline: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    workspace.mkdir(parents=True, exist_ok=True)
    td_kw = {"ignore_cleanup_errors": True} if sys.version_info >= (3, 10) else {}

    with tempfile.TemporaryDirectory(**td_kw) as b_tmp:
        b_dir = Path(b_tmp)
        accel = compile_india_accel_lib(b_dir)
        cdll_cert = compile_c_libs(b_dir)[0]

        (x10, y10, meta10), (x62, y62, meta62) = provision_india_samples(
            workspace, accel, mode=mode, pbf_override=pbf_path, offline=offline
        )

        # =====================================================================
        # PART 1: 10M IND (Table 5, Figure 9 Sensitivity, Figure 10a Ablation)
        # =====================================================================
        print(f"[india_rtree] Evaluating 10M IND ({len(x10):,} points) across B={FANOUTS}...", flush=True)
        rs10 = RankSpace(x10, y10)
        wl10 = _build_full_workload(rs10, x10, y10, mode)
        rects10 = wl10["rects"]
        n_sw10, n_gr10 = wl10["n_sw"], wl10["n_gr"]
        gr_Slice10 = slice(n_sw10, n_sw10 + n_gr10)
        gr_labels10 = wl10["gr_labels"]
        hists_10 = {h: Histogram(rs10, h) for h in ((6, 8, 10) if mode == "smoke" else HISTS)}
        def_h10 = 8 if mode == "smoke" else DEFAULT["h"]

        table5_10m: Dict[str, Any] = {}
        ablation_10m: Dict[str, Any] = {}
        sensitivity_hc_10m: Dict[str, Any] = {}
        total_violations_10m = 0
        total_searches_10m = 0

        for curve in CURVES:
            geom10 = query_geometry(rs10.bits, curve, [tuple(int(v) for v in r) for r in rects10])
            curve_grid_rows: List[Dict[str, Any]] = []
            t0_10 = FastCPackedTree(rs10, curve, FANOUTS[0], accel)
            shared_pxy10 = (t0_10.px, t0_10.py)
            del t0_10

            for B in FANOUTS:
                tree = FastCPackedTree(rs10, curve, B, accel, pre_sorted=shared_pxy10)
                info = tree.info()
                lv_reads, k_arr = tree.search_batch(rects10)
                act_A = 1 + lv_reads.sum(axis=1)
                rsr_lvs = tree_lines(tree)
                rsr_A = np.ones(len(rects10), dtype=np.int64)
                for lv_d in rsr_lvs:
                    rsr_A += -(-k_arr // lv_d["capacity"]) + 4 * lv_d["line_nodes"]

                u_h_def = _cert_u_hist_c(cdll_cert, rs10.bits, curve, rs10.n, hists_10[def_h10], info, rects10)
                viol_b = int(np.count_nonzero(u_h_def < act_A))
                total_violations_10m += viol_b
                total_searches_10m += len(rects10)
                if viol_b > 0:
                    raise AssertionError(f"10M IND {curve} B={B}: {viol_b} bound violations!")

                if B == DEFAULT["B"]:
                    t_stats = tree.stats()
                    leaf_s = t_stats["levels"][0]
                    uk_all = 1 + certificate_levels(geom10, rects10, k_arr, rs10.n, info, hist=None).sum(1)
                    allpos_all = all_position_bound(rects10, k_arr, rs10.bits, curve, B, tree.height)
                    viol_uk = int(np.count_nonzero(uk_all < act_A))
                    viol_ap = int(np.count_nonzero(allpos_all < act_A))
                    if viol_uk > 0 or viol_ap > 0:
                        raise AssertionError(f"10M IND {curve} U_k/allpos violation!")

                    # Exact Table 5 grid mask: workload=="grid" & area==1e-4 & aspect==1 (matches plot_eval_rankspace.summarize!)
                    grid_def_idx = [
                        n_sw10 + gi
                        for gi, (ar, asp) in enumerate(gr_labels10)
                        if math.isclose(ar, DEFAULT["area"]) and asp == DEFAULT["aspect"]
                    ]
                    table5_10m[curve] = {
                        "leaf_area": round(leaf_s["area_sum"], 2),
                        "leaf_perim": round(leaf_s["perimeter_sum"]),
                        "leaf_perim_exact": round(leaf_s["perimeter_sum"], 1),
                        "A_grid": round(float(act_A[grid_def_idx].mean()), 1),
                        "Uk_over_A_mean": round(float(np.mean(uk_all / act_A)), 1),
                        "UH_over_A_mean": round(float(np.mean(u_h_def / act_A)), 1),
                        "allpos_over_A_mean": round(float(np.mean(allpos_all / act_A)), 1),
                        "RSR_over_A_mean": round(float(np.mean(rsr_A / act_A))),
                        "violations_all_fanouts": 0,
                    }
                    ablation_10m[curve] = _compute_ablation_10m(
                        rs10, hists_10[def_h10], geom10, rects10, info, act_A, u_h_def
                    )

                if curve == "HC":
                    uh_by_ell = {}
                    if B == DEFAULT["B"]:
                        for h_ell, h_obj in hists_10.items():
                            uh_by_ell[h_ell] = _cert_u_hist_c(cdll_cert, rs10.bits, curve, rs10.n, h_obj, info, rects10[gr_Slice10])
                    for gi, (ar, asp) in enumerate(gr_labels10):
                        q_idx = n_sw10 + gi
                        row_g = {
                            "B": B, "area": ar, "aspect": asp,
                            "A": int(act_A[q_idx]), "U_H": int(u_h_def[q_idx]), "RSR": int(rsr_A[q_idx]),
                        }
                        if B == DEFAULT["B"]:
                            for h_ell, arr_h in uh_by_ell.items():
                                row_g[f"U_H_h{h_ell}"] = int(arr_h[gi])
                        curve_grid_rows.append(row_g)
                del tree
                gc.collect()

            if curve == "HC":
                # Aggregate exact Figure 9 sensitivity curves on 10M IND (HC)
                by_area, by_aspect, by_B, by_ell = {}, {}, {}, {}
                for ar in sorted({r["area"] for r in curve_grid_rows}):
                    sub = [r for r in curve_grid_rows if r["B"] == DEFAULT["B"] and r["aspect"] == DEFAULT["aspect"] and math.isclose(r["area"], ar)]
                    if sub:
                        by_area[str(ar)] = {m: round(float(np.mean([x[m] for x in sub])), 3) for m in ("A", "U_H", "RSR")}
                for asp in sorted({r["aspect"] for r in curve_grid_rows}):
                    sub = [r for r in curve_grid_rows if r["B"] == DEFAULT["B"] and math.isclose(r["area"], DEFAULT["area"]) and r["aspect"] == asp]
                    if sub:
                        by_aspect[str(asp)] = {m: round(float(np.mean([x[m] for x in sub])), 3) for m in ("A", "U_H", "RSR")}
                for b_val in [b for b in (4, 16, 64, 256) if b in FANOUTS]:
                    sub = [r for r in curve_grid_rows if r["B"] == b_val and math.isclose(r["area"], DEFAULT["area"]) and r["aspect"] == DEFAULT["aspect"]]
                    if sub:
                        by_B[str(b_val)] = {m: round(float(np.mean([x[m] for x in sub])), 3) for m in ("A", "U_H", "RSR")}
                sub_base = [r for r in curve_grid_rows if r["B"] == DEFAULT["B"] and math.isclose(r["area"], DEFAULT["area"]) and r["aspect"] == DEFAULT["aspect"]]
                for h_ell in sorted(hists_10.keys()):
                    by_ell[str(h_ell)] = {
                        "A": round(float(np.mean([x["A"] for x in sub_base])), 3),
                        "U_H": round(float(np.mean([x[f"U_H_h{h_ell}"] for x in sub_base])), 3),
                        "RSR": round(float(np.mean([x["RSR"] for x in sub_base])), 3),
                    }
                sensitivity_hc_10m = {"by_area": by_area, "by_aspect": by_aspect, "by_fanout": by_B, "by_ell": by_ell}

        del rs10, hists_10, x10, y10
        gc.collect()

        # =====================================================================
        # PART 2: 62.2M IND (All 5 Fanouts + Figure 8 Sweep + Blind Shuffle)
        # =====================================================================
        print(f"[india_rtree] Evaluating 62.2M IND ({len(x62):,} points) across B={FANOUTS}...", flush=True)
        rs62 = RankSpace(x62, y62)
        wl62 = _build_full_workload(rs62, x62, y62, mode)
        rects62 = wl62["rects"]
        n_sw62, n_gr62 = wl62["n_sw"], wl62["n_gr"]
        ell62 = 8 if mode == "smoke" else 11
        hist62 = Histogram(rs62, ell62)

        total_violations_62m = 0
        total_searches_62m = 0
        rsr_over_a_62m: Dict[str, float] = {}
        uh_over_a_62m: Dict[str, float] = {}
        plot_npz_dict: Dict[str, np.ndarray] = {}
        sweep_summary_62m: Dict[str, Any] = {}
        blind_shuffle_62m: Dict[str, Any] = {}

        for curve in CURVES:
            t0_62 = FastCPackedTree(rs62, curve, FANOUTS[0], accel)
            shared_pxy62 = (t0_62.px, t0_62.py)
            del t0_62
            for B in FANOUTS:
                tree = FastCPackedTree(rs62, curve, B, accel, pre_sorted=shared_pxy62)
                info = tree.info()
                lv_reads, k_arr = tree.search_batch(rects62)
                act_A = 1 + lv_reads.sum(axis=1)
                rsr_lvs = tree_lines(tree)
                rsr_A = np.ones(len(rects62), dtype=np.int64)
                for lv_d in rsr_lvs:
                    rsr_A += -(-k_arr // lv_d["capacity"]) + 4 * lv_d["line_nodes"]
                u_h = _cert_u_hist_c(cdll_cert, rs62.bits, curve, rs62.n, hist62, info, rects62)
                viol_b = int(np.count_nonzero(u_h < act_A))
                total_violations_62m += viol_b
                total_searches_62m += len(rects62)
                if viol_b > 0:
                    raise AssertionError(f"62.2M IND {curve} B={B}: {viol_b} bound violations!")

                if B == DEFAULT["B"]:
                    uh_over_a_62m[curve] = round(float(np.mean(u_h / act_A)), 2)
                    rsr_over_a_62m[curve] = round(float(np.mean(rsr_A / act_A)), 1)

                    if curve == "HC":
                        sw_axes = wl62["sw_axes"]
                        sw_r = rects62[:n_sw62]
                        sw_A = act_A[:n_sw62]
                        sw_U = u_h[:n_sw62]
                        sw_R = rsr_A[:n_sw62]
                        sw_k = k_arr[:n_sw62]
                        x_mask = np.array([a == "x" for a in sw_axes], dtype=bool)
                        y_mask = ~x_mask

                        lv2 = tree.levels[min(1, len(tree.levels) - 1)]
                        samp_idx = np.random.default_rng(0).choice(rs62.n, min(rs62.n, 30_000), replace=False)
                        plot_npz_dict = {
                            "n": np.array([rs62.n], dtype=np.int64),
                            "pts_rx": rs62.rx[samp_idx].astype(np.int32),
                            "pts_ry": rs62.ry[samp_idx].astype(np.int32),
                            "lv2_minx": lv2["minx"].astype(np.int32),
                            "lv2_miny": lv2["miny"].astype(np.int32),
                            "lv2_maxx": lv2["maxx"].astype(np.int32),
                            "lv2_maxy": lv2["maxy"].astype(np.int32),
                            "gx_x1": sw_r[x_mask, 0], "gx_y1": sw_r[x_mask, 1],
                            "gx_x2": sw_r[x_mask, 2], "gx_y2": sw_r[x_mask, 3],
                            "gx_k": sw_k[x_mask], "gx_A": sw_A[x_mask], "gx_UH": sw_U[x_mask], "gx_RSR": sw_R[x_mask],
                            "gy_x1": sw_r[y_mask, 0], "gy_y1": sw_r[y_mask, 1],
                            "gy_x2": sw_r[y_mask, 2], "gy_y2": sw_r[y_mask, 3],
                            "gy_k": sw_k[y_mask], "gy_A": sw_A[y_mask], "gy_UH": sw_U[y_mask], "gy_RSR": sw_R[y_mask],
                        }
                        many = sw_k >= 1000
                        k0 = sw_k == 0
                        sweep_summary_62m = {
                            "queries": int(n_sw62),
                            "violations": 0,
                            "k_min": int(sw_k.min()),
                            "k_max": int(sw_k.max()),
                            "A_min": int(sw_A.min()),
                            "A_max": int(sw_A.max()),
                            "slack_k1000_mean": round(float(np.mean(sw_U[many] / sw_A[many])), 2) if np.any(many) else None,
                            "k0_count": int(np.sum(k0)),
                            "k0_RSR_min": int(sw_R[k0].min()) if np.any(k0) else int(sw_R.min()),
                            "k0_RSR_max": int(sw_R[k0].max()) if np.any(k0) else int(sw_R.max()),
                        }

                    # Blind intra-cell shuffle at ell = 11 on sweep + grid queries (matches eval_blind_shuffle!)
                    sg_n = n_sw62 + n_gr62
                    sg_rects = rects62[:sg_n]
                    orig_sg_A = act_A[:sg_n]
                    orig_sg_U = u_h[:sg_n]
                    vx, vy = shuffled(rs62.rx, rs62.ry, rs62.bits - ell62, np.random.default_rng([SEED, 1]))
                    shuf_space = SimpleNamespace(n=rs62.n, bits=rs62.bits, rx=vx, ry=vy)
                    shuf_hist = Histogram(shuf_space, ell62)
                    if not np.array_equal(hist62.counts, shuf_hist.counts):
                        raise AssertionError("Shuffle altered ell histogram counts!")
                    shuf_tree = FastCPackedTree(shuf_space, curve, B, accel)
                    shuf_lv, _ = shuf_tree.search_batch(sg_rects)
                    shuf_A = 1 + shuf_lv.sum(axis=1)
                    shuf_viol = int(np.count_nonzero(orig_sg_U < shuf_A))
                    if shuf_viol > 0:
                        raise AssertionError(f"62.2M IND shuffle produced {shuf_viol} violations!")
                    changed_pct = round(100.0 * float(np.mean(shuf_A != orig_sg_A)), 1)
                    max_rat = round(float(np.max(np.maximum(shuf_A / orig_sg_A, orig_sg_A / shuf_A))), 2)
                    blind_shuffle_62m[curve] = {
                        "queries_checked": sg_n,
                        "hist_ell": ell62,
                        "U_H_identical": True,
                        "violations_after_shuffle": 0,
                        "A_changed_pct": changed_pct,
                        "max_A_change_ratio": max_rat,
                    }
                    del shuf_tree, vx, vy, shuf_space, shuf_hist

                del tree
                gc.collect()

    out = {
        "mode": mode,
        "dataset": "IND (OpenStreetMap India, Geofabrik)",
        "bbox_lon_lat": list(INDIA_BBOX),
        "meta_10m": meta10,
        "meta_62m": meta62,
        "searches_10m": total_searches_10m,
        "searches_62m": total_searches_62m,
        "total_bound_violations": total_violations_10m + total_violations_62m,
        "table5_10m_B102": table5_10m,
        "certificate_ablation_10m_ind": ablation_10m,
        "sensitivity_10m_hc": sensitivity_hc_10m,
        "uh_over_a_62m_B102": uh_over_a_62m,
        "rsr_over_a_62m_B102": rsr_over_a_62m,
        "sweep_62m_hc": sweep_summary_62m,
        "blind_shuffle_62m_ell11": blind_shuffle_62m,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    target_dir = out_dir if out_dir is not None else (SYNC_DIR if mode == "full" else workspace / "smoke_results")
    target_dir.mkdir(parents=True, exist_ok=True)
    json_dst = target_dir / "india_rtree.json"
    npz_dst = target_dir / "india_rtree_plot.npz"
    json_dst.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    np.savez_compressed(npz_dst, **plot_npz_dict)
    print(f"[india_rtree] Wrote {json_dst} and {npz_dst} in {out['elapsed_sec']}s (0 violations)", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("smoke", "full"), default="full")
    ap.add_argument("--workspace", type=Path, default=ROOT / "artifacts" / "devbox_workspace")
    ap.add_argument("--pbf-path", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()
    run_india_rtree(args.workspace, mode=args.mode, pbf_path=args.pbf_path, out_dir=args.out_dir, offline=args.offline)


if __name__ == "__main__":
    main()
