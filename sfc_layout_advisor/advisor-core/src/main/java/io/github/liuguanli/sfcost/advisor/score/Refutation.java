package io.github.liuguanli.sfcost.advisor.score;

import io.github.liuguanli.sfcost.advisor.data.ColumnBox;
import io.github.liuguanli.sfcost.advisor.query.Conjunct;
import io.github.liuguanli.sfcost.advisor.query.Query;
import io.github.liuguanli.sfcost.advisor.query.Workload;
import java.util.List;

/**
 * Min/max refutation of a unit by a query (Lemma sql_sound in the paper). It never refutes a unit
 * that a min/max-based reader would keep:
 *
 * <ul>
 *   <li>a column with only nulls refutes every comparison on that column;
 *   <li>a column that saw NaN never refutes, because readers may drop floating statistics then;
 *   <li>otherwise a lower bound refutes when {@code max < bound} and an upper bound when {@code min
 *       > bound}.
 * </ul>
 */
public final class Refutation {
  private Refutation() {}

  public static boolean refutes(Query query, ColumnBox a, ColumnBox b) {
    for (Conjunct c : query.conjuncts) {
      ColumnBox box = c.column == 0 ? a : b;
      if (box.nonNull == 0) {
        return true;
      }
      if (box.nan > 0) {
        continue;
      }
      if (c.lower ? box.max < c.bound : box.min > c.bound) {
        return true;
      }
    }
    return false;
  }

  /** Adds {@code multiplicity} to {@code v[q]} for every query {@code q} that keeps the unit. */
  public static void count(Workload workload, ColumnBox a, ColumnBox b, long multiplicity, long[] v) {
    List<Query> queries = workload.queries();
    for (int q = 0; q < queries.size(); q++) {
      if (!refutes(queries.get(q), a, b)) {
        v[q] += multiplicity;
      }
    }
  }
}
