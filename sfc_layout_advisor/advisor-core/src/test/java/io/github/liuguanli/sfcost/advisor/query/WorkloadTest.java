package io.github.liuguanli.sfcost.advisor.query;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import io.github.liuguanli.sfcost.advisor.data.Ordinals;
import io.github.liuguanli.sfcost.advisor.json.Json;
import java.math.BigDecimal;
import java.util.function.BiPredicate;
import org.junit.jupiter.api.Test;

class WorkloadTest {
  static final String[] COLS = {"u", "v"};
  static final ColumnType[] TYPES = {ColumnType.LONG, ColumnType.DOUBLE};

  private static boolean holds(Query q, long uPayload, long vPayload) {
    for (Conjunct c : q.conjuncts) {
      long ord = Ordinals.of(TYPES[c.column], c.column == 0 ? uPayload : vPayload);
      if (c.lower ? ord < c.bound : ord > c.bound) {
        return false;
      }
    }
    return true;
  }

  private static BiPredicate<BigDecimal, BigDecimal> op(String op) {
    switch (op) {
      case ">=":
        return (x, k) -> x.compareTo(k) >= 0;
      case ">":
        return (x, k) -> x.compareTo(k) > 0;
      case "<=":
        return (x, k) -> x.compareTo(k) <= 0;
      case "<":
        return (x, k) -> x.compareTo(k) < 0;
      default:
        return (x, k) -> x.compareTo(k) == 0;
    }
  }

  private static BiPredicate<Double, Double> doubleOp(String op) {
    switch (op) {
      case ">=":
        return (x, k) -> x >= k;
      case ">":
        return (x, k) -> x > k;
      case "<=":
        return (x, k) -> x <= k;
      case "<":
        return (x, k) -> x < k;
      default:
        return (x, k) -> x.doubleValue() == k.doubleValue();
    }
  }

  @Test
  void integerBoundsMatchSqlSemantics() {
    String[] ops = {">=", ">", "<=", "<", "="};
    String[] literals = {"3", "2.5", "-2.5", "-3", "0", "1e1", "99999999999999999999"};
    for (String o : ops) {
      for (String lit : literals) {
        Workload w = Workload.parseText("u " + o + " " + lit, COLS, TYPES);
        Query q = w.queries().get(0);
        assertTrue(q.ignored.isEmpty());
        for (long x = -12; x <= 12; x++) {
          boolean sql = op(o).test(BigDecimal.valueOf(x), new BigDecimal(lit));
          assertEquals(sql, holds(q, x, 0), "u " + o + " " + lit + " at " + x);
        }
      }
    }
  }

  @Test
  void floatingBoundsAreExactAwayFromZeroAndSoundAtZero() {
    String[] ops = {">=", ">", "<=", "<", "="};
    String[] literals = {"1.5", "-0.25", "0", "-0.0", "3"};
    for (String o : ops) {
      for (String lit : literals) {
        double k = Double.parseDouble(lit);
        Query q = Workload.parseText("v " + o + " " + lit, COLS, TYPES).queries().get(0);
        double[] probes = {
          Math.nextDown(k), k, Math.nextUp(k), -0.0, 0.0, k - 1, k + 1, Double.NaN,
          Double.NEGATIVE_INFINITY, Double.POSITIVE_INFINITY
        };
        for (double x : probes) {
          boolean sql;
          if (Double.isNaN(x)) {
            // Spark: NaN is larger than every other value.
            sql = o.startsWith(">");
          } else {
            // IEEE comparison on non-NaN doubles already treats -0.0 and 0.0 as equal.
            sql = doubleOp(o).test(x, k);
          }
          boolean parsed = holds(q, 0, Double.doubleToRawLongBits(x));
          if (sql) {
            assertTrue(parsed, "v " + o + " " + lit + " must keep " + x);
          } else if (k != 0) {
            assertFalse(parsed, "v " + o + " " + lit + " should refute " + x);
          }
        }
      }
    }
  }

  @Test
  void parsesWeightsBetweenMirrorsAndIgnoredPredicates() {
    Workload w =
        Workload.parseText(
            "# comment\n2.5 | u BETWEEN 1 AND 4 AND 7 > v AND city = 'x'\n\nv >= 0 # tail\n",
            COLS,
            TYPES);
    assertEquals(2, w.queries().size());
    Query q = w.queries().get(0);
    assertEquals(2.5, q.weight);
    assertEquals(3, q.conjuncts.size());
    assertEquals(1, q.ignored.size());
    assertEquals(3.5, w.totalWeight());
    assertTrue(holds(q, 2, Double.doubleToRawLongBits(6.9)));
    assertFalse(holds(q, 5, Double.doubleToRawLongBits(6.9)));
    assertFalse(holds(q, 2, Double.doubleToRawLongBits(7.0)));
    assertThrows(IllegalArgumentException.class, () -> Workload.parseText("u > 1 OR v < 2", COLS, TYPES));
    assertThrows(IllegalArgumentException.class, () -> Workload.parseText("(u > 1)", COLS, TYPES));
    assertThrows(IllegalArgumentException.class, () -> Workload.parseText("# none", COLS, TYPES));
  }

  @Test
  void jsonRoundTripKeepsTheHash() {
    Workload w = Workload.parseText("2 | u >= 1 AND v < 3\nv = 4", COLS, TYPES);
    Object json = Json.parse(Json.write(w.toJson()));
    Workload back = Workload.fromJson(json, COLS, TYPES);
    assertEquals(w.sha256(), back.sha256());
    Workload other = Workload.parseText("2 | u >= 1 AND v < 3\nv = 5", COLS, TYPES);
    assertNotEquals(w.sha256(), other.sha256());
    Workload list =
        Workload.fromJson(Json.parse("[\"u > 1\", {\"weight\": 3, \"where\": \"v <= 2\"}]"), COLS, TYPES);
    assertEquals(4.0, list.totalWeight());
  }
}
