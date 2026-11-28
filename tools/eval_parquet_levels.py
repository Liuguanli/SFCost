#!/usr/bin/env python3
"""Do Score_l and U_t also bound the retained pages and files?

Runs the regime simulator of ``eval_parquet_regimes`` at the harness's page
(1,024 rows) and file (262,144 rows) sizes on the same 2,800 predicates, and
reports, per layout and size, violations and the ratio of each bound to the
retained units (total over predicates, and the median of per-predicate ratios
among predicates that retain at least one unit).  Outputs go to
``artifacts/eval-parquet-regimes/levels/<dataset>/``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools import eval_parquet_regimes as reg  # noqa: E402

SIZES = {"pages": 1024, "files": 262144}


def summarize(name: str, out_root: Path) -> dict:
    z = np.load(out_root / name / "sim.npz")
    info = json.loads((out_root / name / "sim_info.json").read_text())
    bits = info["bits"]
    out = {"dataset": name, "rows": info["rows"], "bits": bits, "queries": info["queries"], "levels": {}}
    for level, k in SIZES.items():
        act = z[f"actual_k{k}"]
        bounds = {f"score_l{lv}": z[f"score_l{lv}_k{k}"] for lv in info["levels"]}
        bounds["ut"] = z[f"ut_k{k}"]
        bounds["acell"] = z[f"acell_k{k}"]
        rep = {"rows_per_unit": k, "units": -(-info["rows"] // k), "layouts": {}}
        for ci, c in enumerate(reg.CURVES):
            a = act[:, ci].astype(float)
            pos = a > 0
            row = {"retained_total": int(a.sum())}
            for b, arr in bounds.items():
                x = arr[:, ci].astype(float)
                row[b] = {"violations": int((x < a - 1e-9).sum()),
                          "total_ratio": round(float(x.sum() / a.sum()), 4),
                          "median_ratio": round(float(np.median(x[pos] / a[pos])), 4)}
            row["score_lp_ne_acell"] = int((bounds[f"score_l{bits}"][:, ci] != bounds["acell"][:, ci]).sum())
            rep["layouts"][reg.LAYOUT[c]] = row
        out["levels"][level] = rep
    out["violations_total"] = sum(v["violations"] for lv in out["levels"].values() for row in lv["layouts"].values()
                                  for v in row.values() if isinstance(v, dict))
    (out_root / name / "summary.json").write_text(json.dumps(out, indent=1))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="+", choices=("nyc", "tpch"))
    p.add_argument("--output", type=Path, default=reg.OUT / "levels")
    p.add_argument("--summarize-only", action="store_true")
    args = p.parse_args()
    for name in args.datasets:
        if not args.summarize_only:
            reg.simulate(name, tuple(SIZES.values()), (10, reg.LEVELS[name][-1]), (), (), args.output)
        out = summarize(name, args.output)
        print(json.dumps({"dataset": name, "violations_total": out["violations_total"]}), flush=True)


if __name__ == "__main__":
    main()
