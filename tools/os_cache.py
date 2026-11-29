#!/usr/bin/env python3
"""Cross-platform OS Page/Standby Cache Eviction & Cold-Disk / S3 Timing Utilities.

Solves Reviewer Bug #1 ("Uncached DuckDB measured Windows NTFS Standby Page Cache"):
  - Windows: Opens each target Parquet file with Win32 `FILE_FLAG_NO_BUFFERING` (0x20000000),
    which triggers `CcPurgeCacheSection` in the NT Cache Manager to evict that file's cached
    pages from the NTFS Standby/System Cache WITHOUT requiring Administrator privileges.
    When running elevated (or if `EmptyStandbyList.exe` is present), also invokes global
    Standby List purge (`NtSetSystemInformation(SystemMemoryListInformation, MemoryPurgeStandbyList)`).
  - Linux: Calls `os.posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` per file (works unprivileged!)
    and `/proc/sys/vm/drop_caches` when root.
  - macOS: Sets `fcntl(fd, F_NOCACHE, 1)` (`48`) per file handle.
  - S3 / MinIO: Supports optional S3/MinIO endpoint configuration on DuckDB connections so
    remote HTTP range-GET cold I/O can be timed directly alongside local cold NVMe I/O.
"""
from __future__ import annotations

import ctypes
import gc
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np


def _win32_purge_standby_global() -> bool:
    """Best-effort system-wide Windows Standby List purge (succeeds when elevated or tool installed)."""
    esl = shutil.which("EmptyStandbyList") or shutil.which("EmptyStandbyList.exe")
    if esl:
        res = subprocess.run([esl, "standbylist"], capture_output=True)
        if res.returncode == 0:
            return True
    try:
        advapi32 = ctypes.windll.advapi32
        kernel32 = ctypes.windll.kernel32
        ntdll = ctypes.windll.ntdll

        TOKEN_ADJUST_PRIVILEGES = 0x0020
        TOKEN_QUERY = 0x0008
        SE_PRIVILEGE_ENABLED = 0x00000002

        class LUID(ctypes.Structure):
            _fields_ = [("LowPart", ctypes.c_uint32), ("HighPart", ctypes.c_int32)]

        class LUID_AND_ATTRIBUTES(ctypes.Structure):
            _fields_ = [("Luid", LUID), ("Attributes", ctypes.c_uint32)]

        class TOKEN_PRIVILEGES(ctypes.Structure):
            _fields_ = [("PrivilegeCount", ctypes.c_uint32), ("Privileges", LUID_AND_ATTRIBUTES * 1)]

        h_token = ctypes.c_void_p()
        if not advapi32.OpenProcessToken(
            kernel32.GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, ctypes.byref(h_token)
        ):
            return False
        try:
            luid = LUID()
            if not advapi32.LookupPrivilegeValueW(None, "SeProfileSingleProcessPrivilege", ctypes.byref(luid)):
                return False
            tp = TOKEN_PRIVILEGES()
            tp.PrivilegeCount = 1
            tp.Privileges[0].Luid = luid
            tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED
            advapi32.AdjustTokenPrivileges(h_token, False, ctypes.byref(tp), 0, None, None)
            # SystemMemoryListInformation = 80, MemoryPurgeStandbyList = 4
            cmd = ctypes.c_int(4)
            status = ntdll.NtSetSystemInformation(80, ctypes.byref(cmd), ctypes.sizeof(cmd))
            return status == 0
        finally:
            kernel32.CloseHandle(h_token)
    except Exception:
        return False


def _win32_evict_file(path: Path) -> bool:
    """Evict a specific file's cached pages on Windows NTFS via FILE_FLAG_NO_BUFFERING open/close."""
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateFileW.argtypes = [
            ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ]
        kernel32.CreateFileW.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]

        GENERIC_READ = 0x80000000
        FILE_SHARE_ALL = 0x00000001 | 0x00000002 | 0x00000004
        OPEN_EXISTING = 3
        FILE_FLAG_NO_BUFFERING = 0x20000000
        INVALID_HANDLE_VALUE = ctypes.c_void_p(-1).value

        handle = kernel32.CreateFileW(
            str(path.resolve()), GENERIC_READ, FILE_SHARE_ALL,
            None, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, None,
        )
        if handle is None or handle == INVALID_HANDLE_VALUE:
            return False
        kernel32.CloseHandle(handle)
        return True
    except Exception:
        return False


def evict_os_page_cache(files: Iterable[Path], try_global: bool = False) -> Dict[str, Any]:
    """Evict OS page/standby cache for all given files; returns diagnostics dict."""
    gc.collect()
    file_list = [Path(f) for f in files if Path(f).exists()]
    sys_name = platform.system()
    evicted = 0
    method = "none"
    global_purged = False

    if sys_name == "Windows":
        if try_global:
            global_purged = _win32_purge_standby_global()
        for p in file_list:
            if _win32_evict_file(p):
                evicted += 1
        method = "win32_FILE_FLAG_NO_BUFFERING" + ("+NtPurgeStandbyList" if global_purged else "")
    elif sys_name == "Linux":
        if try_global and Path("/proc/sys/vm/drop_caches").exists():
            try:
                Path("/proc/sys/vm/drop_caches").write_text("3\n", encoding="utf-8")
                global_purged = True
            except Exception:
                pass
        fadv = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", 4)
        for p in file_list:
            try:
                fd = os.open(str(p), os.O_RDONLY)
                try:
                    if fadv is not None:
                        os.fsync(fd)
                        fadv(fd, 0, 0, dontneed)
                        evicted += 1
                finally:
                    os.close(fd)
            except Exception:
                pass
        method = "posix_fadvise_DONTNEED" + ("+drop_caches" if global_purged else "")
    elif sys_name == "Darwin":
        import fcntl
        F_NOCACHE = 48
        for p in file_list:
            try:
                fd = os.open(str(p), os.O_RDONLY)
                try:
                    fcntl.fcntl(fd, F_NOCACHE, 1)
                    _ = os.read(fd, 4096)
                    evicted += 1
                finally:
                    os.close(fd)
            except Exception:
                pass
        method = "darwin_F_NOCACHE"

    return {
        "os": sys_name,
        "method": method,
        "files_requested": len(file_list),
        "files_evicted": evicted,
        "global_standby_purged": global_purged,
    }


def configure_duckdb_s3(con: Any, s3_endpoint: Optional[str], s3_access_key: str = "minioadmin",
                        s3_secret_key: str = "minioadmin", use_ssl: bool = False) -> bool:
    """Configure DuckDB httpfs for MinIO/S3 cold object-storage benchmarking when endpoint is provided."""
    if not s3_endpoint:
        return False
    con.execute("INSTALL httpfs; LOAD httpfs;")
    ep = s3_endpoint.replace("http://", "").replace("https://", "").rstrip("/")
    con.execute(f"SET s3_endpoint='{ep}';")
    con.execute(f"SET s3_access_key_id='{s3_access_key}';")
    con.execute(f"SET s3_secret_access_key='{s3_secret_key}';")
    con.execute("SET s3_url_style='path';")
    con.execute(f"SET s3_use_ssl={'true' if use_ssl else 'false'};")
    return True


def time_parquet_cold_and_warm_sql(
    parquet_files: Sequence[Path],
    read_expr_sql: str,
    agg_col: str,
    queries: Sequence[Dict[str, Any]],
    hold_indices: Sequence[int],
    cold_sample_limit: int = 32,
    memory_limit: str = "2GB",
    threads: int = 4,
    s3_uri: Optional[str] = None,
    s3_endpoint: Optional[str] = None,
) -> Dict[str, Any]:
    """Measure BOTH Cold Disk I/O (OS cache purged before each cold query!) and Warm Decompress SQL latency.

    Why per-query OS cache eviction on a stratified subset `cold_sample_limit`?
    Because executing Query 1 on an `INGEST` layout reads nearly the entire Parquet file into the OS
    page cache, so Queries 2..200 would hit RAM unless the file is evicted BEFORE EACH COLD QUERY!
    Evicting the Parquet file(s) via `evict_os_page_cache` before each sampled held-out query measures
    true physical NVMe/SSD cold read latency & throughput (and scales identically across all held-out
    queries), while the full held-out pass records warm decompression + filter CPU latency!
    """
    import duckdb

    hold_list = [int(i) for i in hold_indices]
    if not hold_list:
        return {
            "cold_sql_sec_est": 0.0,
            "cold_mean_sql_ms": 0.0,
            "warm_sql_sec": 0.0,
            "warm_mean_sql_ms": 0.0,
            "per_query_warm_ms": np.zeros(len(queries), dtype=np.float64),
            "cache_eviction": {},
        }

    # Stratified sample across held-out queries for per-query cold OS-cache-evicted measurement
    n_cold = min(len(hold_list), max(8, cold_sample_limit))
    cold_pos = np.linspace(0, len(hold_list) - 1, num=n_cold, dtype=int)
    cold_qids = [hold_list[int(p)] for p in cold_pos]

    # Warm-up a throwaway in-memory query so DuckDB's JIT/extension code is initialized WITHOUT touching target file!
    con_init = duckdb.connect()
    con_init.execute("SELECT COUNT(*), SUM(x) FROM range(100) t(x)").fetchone()
    con_init.close()

    cold_ms_samples: List[float] = []
    last_evict_info: Dict[str, Any] = {}
    for idx_c, qid in enumerate(cold_qids):
        last_evict_info = evict_os_page_cache(parquet_files, try_global=(idx_c == 0))
        con_c = duckdb.connect()
        con_c.execute(f"SET enable_object_cache=false; SET memory_limit='{memory_limit}'; SET threads={threads};")
        q_sql = f"SELECT COUNT(*), SUM({agg_col}) FROM {read_expr_sql} WHERE {queries[qid]['where_sql']}"
        t0 = time.perf_counter()
        con_c.execute(q_sql).fetchone()
        cold_ms_samples.append((time.perf_counter() - t0) * 1000.0)
        con_c.close()

    cold_mean_ms = float(np.mean(cold_ms_samples))
    cold_total_sec_est = (cold_mean_ms * len(hold_list)) / 1000.0

    # Full held-out warm decompression + filter measurement (DuckDB internal cache off, OS page cache warm)
    con_w = duckdb.connect()
    con_w.execute(f"SET enable_object_cache=false; SET memory_limit='{memory_limit}'; SET threads={threads};")
    # Touch 1 query to ensure warm state
    con_w.execute(
        f"SELECT COUNT(*), SUM({agg_col}) FROM {read_expr_sql} WHERE {queries[hold_list[0]]['where_sql']}"
    ).fetchone()
    warm_ms_all = np.zeros(len(queries), dtype=np.float64)
    for qid in hold_list:
        q_sql = f"SELECT COUNT(*), SUM({agg_col}) FROM {read_expr_sql} WHERE {queries[qid]['where_sql']}"
        t0 = time.perf_counter()
        con_w.execute(q_sql).fetchone()
        warm_ms_all[qid] = (time.perf_counter() - t0) * 1000.0
    con_w.close()

    s3_mean_ms: Optional[float] = None
    if s3_uri and s3_endpoint:
        s3_samples = []
        for qid in cold_qids[: min(12, len(cold_qids))]:
            con_s3 = duckdb.connect()
            con_s3.execute(f"SET enable_object_cache=false; SET memory_limit='{memory_limit}'; SET threads={threads};")
            configure_duckdb_s3(con_s3, s3_endpoint)
            q_sql = f"SELECT COUNT(*), SUM({agg_col}) FROM read_parquet('{s3_uri}') WHERE {queries[qid]['where_sql']}"
            t0 = time.perf_counter()
            con_s3.execute(q_sql).fetchone()
            s3_samples.append((time.perf_counter() - t0) * 1000.0)
            con_s3.close()
        s3_mean_ms = round(float(np.mean(s3_samples)), 2)

    return {
        "cold_queries_sampled": n_cold,
        "cold_mean_sql_ms": round(cold_mean_ms, 2),
        "cold_p50_sql_ms": round(float(np.median(cold_ms_samples)), 2),
        "cold_sql_sec_est": round(cold_total_sec_est, 3),
        "warm_mean_sql_ms": round(float(np.mean(warm_ms_all[hold_list])), 2),
        "warm_sql_sec": round(float(np.sum(warm_ms_all[hold_list])) / 1000.0, 3),
        "s3_cold_mean_sql_ms": s3_mean_ms,
        "per_query_warm_ms": warm_ms_all,
        "cache_eviction": last_evict_info,
    }
