import unittest

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.dataset as ds

from tools import eval_parquet_sqlforms as sf
from tools.eval_parquet_layouts import DatasetSpec

BITS = 5
SIDE = 1 << BITS


def make_spec(kind):
    if kind == "int":
        return DatasetSpec("tpch", "", None, 0, 0, 0, 0, BITS, "u", "v", 9000, 9000 + SIDE - 1,
                           9010, 9010 + SIDE - 1, 0, SIDE - 1, 0, SIDE - 1, "")
    return DatasetSpec("nyc", "", None, 0, 0, 0, 0, BITS, "u", "v", -74.25, -73.7, 40.5, 40.92,
                       0, SIDE - 1, 0, SIDE - 1, "")


def make_rows(rng, spec, n):
    if spec.dataset == "tpch":
        u = rng.integers(spec.u_min, spec.u_max + 1, n)
        v = rng.integers(spec.v_min, spec.v_max + 1, n)
    else:
        u = rng.uniform(spec.u_min, spec.u_max, n)
        v = rng.uniform(spec.v_min, spec.v_max, n)
        u[:2], v[:2] = (spec.u_min, spec.u_max), (spec.v_min, spec.v_max)
    w = rng.integers(0, 10, n)
    gu, _ = sf.make_cell(spec, "u")
    gv, _ = sf.make_cell(spec, "v")
    cu = np.asarray([gu(x) for x in u], dtype=np.int64)
    cv = np.asarray([gv(x) for x in v], dtype=np.int64)
    return {"u": u, "v": v, "w": w}, cu, cv


def rand_value(rng, spec, col, cols):
    if rng.random() < 0.3:
        x = cols[col][int(rng.integers(0, len(cols[col])))]
        return int(x) if spec.dataset == "tpch" else float(x)
    lo, hi = (spec.u_min, spec.u_max) if col == "u" else (spec.v_min, spec.v_max)
    if spec.dataset == "tpch":
        return int(rng.integers(lo - 3, hi + 4))
    span = hi - lo
    return float(rng.uniform(lo - 0.05 * span, hi + 0.05 * span))


def rand_leaf(rng, spec, cols, allow_res):
    col = ("u", "v", "w")[int(rng.integers(0, 3))]
    if col == "w":
        a, b = sorted(int(x) for x in rng.integers(0, 10, 2))
        return sf.Rng("w", a, b)
    kind = int(rng.integers(0, 6 if allow_res else 5))
    if kind == 0:
        return sf.In(col, sorted({rand_value(rng, spec, col, cols) for _ in range(int(rng.integers(1, 4)))}))
    if kind == 1:
        x = rand_value(rng, spec, col, cols)
        return sf.Rng(col, x, x)
    if kind == 2:
        return sf.Rng(col, rand_value(rng, spec, col, cols), None, bool(rng.integers(0, 2)), False)
    if kind == 3:
        return sf.Rng(col, None, rand_value(rng, spec, col, cols), False, bool(rng.integers(0, 2)))
    if kind == 4:
        a, b = rand_value(rng, spec, col, cols), rand_value(rng, spec, col, cols)
        return sf.Rng(col, a, b, bool(rng.integers(0, 2)), bool(rng.integers(0, 2)))
    return sf.Res("u < v", ds.field("u") < ds.field("v"), lambda cols: cols["u"] < cols["v"])


def rand_tree(rng, spec, cols, depth=0, allow_res=True):
    if depth >= 2 or rng.random() < 0.3:
        return rand_leaf(rng, spec, cols, allow_res)
    kids = [rand_tree(rng, spec, cols, depth + 1, allow_res) for _ in range(int(rng.integers(1, 4)))]
    return sf.And(kids) if rng.random() < 0.6 else sf.Or(kids)


def unit_stats(cols, cu, cv, order, k):
    starts = np.arange(0, len(order), k)
    st = {}
    for c, a in cols.items():
        a = a[order]
        st[c] = (np.minimum.reduceat(a, starts), np.maximum.reduceat(a, starts), np.ones(len(starts), dtype=bool))
    cu, cv = cu[order], cv[order]
    boxes = np.stack([np.minimum.reduceat(cu, starts), np.minimum.reduceat(cv, starts),
                      np.maximum.reduceat(cu, starts) + 1, np.maximum.reduceat(cv, starts) + 1], axis=1)
    return st, boxes, starts


class QuantizationTests(unittest.TestCase):
    def test_dnf_expands_in_lists_and_disjunctions(self):
        node = sf.And([sf.Or([sf.Rng("u", 1, 2), sf.Rng("u", 5, 6)]), sf.In("v", [3, 4]), sf.Rng("w", 0, 1)])
        terms = sf.dnf(node, ("u", "v"))
        self.assertEqual(len(terms), 4)
        self.assertTrue(all(len(t) == 2 and {r.col for r in t} == {"u", "v"} for t in terms))

    def test_every_matching_row_lies_in_a_quantized_rectangle(self):
        rng = np.random.default_rng(7)
        for kind in ("int", "float"):
            spec = make_spec(kind)
            cols, cu, cv = make_rows(rng, spec, 400)
            for _ in range(300):
                node = rand_tree(rng, spec, cols)
                rects = sf.qbar_rects(node, spec)
                hit = sf.to_mask(node, cols)
                inside = np.zeros(len(cu), dtype=bool)
                for x1, y1, x2, y2 in rects:
                    inside |= (x1 <= cu) & (cu < x2) & (y1 <= cv) & (cv < y2)
                self.assertFalse((hit & ~inside).any(), f"{kind}: {sf.to_sql(node, sf.Ctx(spec))}")


class ReaderModelTests(unittest.TestCase):
    def test_model_keeps_answer_units_and_stays_within_the_bound(self):
        rng = np.random.default_rng(11)
        for kind in ("int", "float"):
            spec = make_spec(kind)
            cols, cu, cv = make_rows(rng, spec, 600)
            orders = [rng.permutation(600), np.lexsort((cv, cu))]
            for _ in range(200):
                node = rand_tree(rng, spec, cols)
                hit = sf.to_mask(node, cols)
                rects = sf.qbar_rects(node, spec)
                for order in orders:
                    for k in (7, 32, 100):
                        st, boxes, starts = unit_stats(cols, cu, cv, order, k)
                        keep = sf.possible(node, st)
                        answer = np.logical_or.reduceat(hit[order], starts)
                        self.assertFalse((answer & ~keep).any())
                        union = np.zeros(len(starts), dtype=bool)
                        for r in rects:
                            union |= sf.meets(boxes, r)
                        self.assertFalse((keep & ~union).any(), f"{kind} k={k}: {sf.to_sql(node, sf.Ctx(spec))}")
                        self.assertLessEqual(int(keep.sum()), sum(int(sf.meets(boxes, r).sum()) for r in rects))

    def test_units_without_statistics_are_kept(self):
        st = {"u": (np.array([0, 0]), np.array([1, 1]), np.array([True, False]))}
        np.testing.assert_array_equal(sf.possible(sf.Rng("u", 5, 6), st), [False, True])


class EngineAgreementTests(unittest.TestCase):
    def _check(self, spec, dates):
        rng = np.random.default_rng(3)
        cols, _, _ = make_rows(rng, spec, 500)
        arrays = {c: pa.array(a) for c, a in cols.items()}
        for c in dates:
            arrays[c] = pa.array(cols[c].astype(np.int32), pa.int32()).cast(pa.date32())
        table = pa.table(arrays)
        con = duckdb.connect()
        con.register("t", table)
        ctx = sf.Ctx(spec, set(dates))
        dataset = ds.dataset(table)
        for _ in range(150):
            node = rand_tree(rng, spec, cols)
            want = int(sf.to_mask(node, cols).sum())
            sql = sf.to_sql(node, ctx)
            self.assertEqual(con.execute(f"SELECT count(*) FROM t WHERE {sql}").fetchone()[0], want, sql)
            self.assertEqual(dataset.to_table(filter=sf.to_expr(node, ctx)).num_rows, want, sql)

    def test_sql_and_arrow_filters_match_numpy(self):
        self._check(make_spec("float"), ())
        self._check(make_spec("int"), ())

    def test_date_literals_match_numpy(self):
        self._check(make_spec("int"), ("u", "v"))


if __name__ == "__main__":
    unittest.main()
