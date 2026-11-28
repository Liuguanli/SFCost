package io.github.liuguanli.sfcost.advisor.data;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.Random;
import org.junit.jupiter.api.Test;

class OrdinalsTest {
  /** Spark SQL order for doubles: -0.0 == 0.0 and NaN is the largest value. */
  private static int sparkCompare(double x, double y) {
    if (Double.isNaN(x)) {
      return Double.isNaN(y) ? 0 : 1;
    }
    if (Double.isNaN(y)) {
      return -1;
    }
    return x < y ? -1 : x > y ? 1 : 0;
  }

  @Test
  void doublesFollowSparkOrder() {
    Random r = new Random(3);
    double[] special = {
      Double.NEGATIVE_INFINITY, -Double.MAX_VALUE, -1.0, -Double.MIN_VALUE, -0.0, 0.0,
      Double.MIN_VALUE, Double.MIN_NORMAL, 1.0, Double.MAX_VALUE, Double.POSITIVE_INFINITY,
      Double.NaN, Double.longBitsToDouble(0x7ff8000000000001L), Double.longBitsToDouble(0xfff8000000000000L)
    };
    double[] values = new double[special.length + 400];
    System.arraycopy(special, 0, values, 0, special.length);
    for (int i = special.length; i < values.length; i++) {
      values[i] = i % 2 == 0 ? r.nextGaussian() * 1e3 : Double.longBitsToDouble(r.nextLong());
    }
    for (double x : values) {
      for (double y : values) {
        assertEquals(
            Integer.signum(sparkCompare(x, y)),
            Long.signum(Long.compare(Ordinals.ofDouble(x), Ordinals.ofDouble(y))),
            x + " vs " + y);
      }
    }
  }

  @Test
  void neighbouringDoublesHaveNeighbouringOrdinals() {
    assertEquals(0, Ordinals.ofDouble(-0.0));
    assertEquals(0, Ordinals.ofDouble(0.0));
    assertEquals(1, Ordinals.ofDouble(Double.MIN_VALUE));
    assertEquals(-1, Ordinals.ofDouble(-Double.MIN_VALUE));
    double[] xs = {-3.5, -1e-300, 1e-300, 2.0, 1e300};
    for (double x : xs) {
      assertEquals(Ordinals.ofDouble(x) + 1, Ordinals.ofDouble(Math.nextUp(x)));
      assertEquals(x, Ordinals.toDouble(Ordinals.ofDouble(x)));
    }
    assertTrue(Ordinals.NAN_ORDINAL > Ordinals.ofDouble(Double.POSITIVE_INFINITY));
  }

  @Test
  void payloadsKeepFloatWidening() {
    long p = ColumnType.FLOAT.parsePayload("0.1");
    assertEquals((double) 0.1f, Double.longBitsToDouble(p));
    assertEquals(-7, ColumnType.INT.parsePayload(" -7 "));
    assertEquals(Long.MAX_VALUE, ColumnType.LONG.parsePayload("9223372036854775807"));
    assertTrue(Ordinals.isNaN(ColumnType.DOUBLE, ColumnType.DOUBLE.payloadOf(Double.NaN)));
    assertEquals(ColumnType.LONG, ColumnType.parse("bigint"));
  }

  @Test
  void columnBoxTracksNullsAndNaN() {
    ColumnBox box = new ColumnBox();
    box.add(ColumnType.DOUBLE, 0, true);
    box.add(ColumnType.DOUBLE, ColumnType.DOUBLE.payloadOf(Double.NaN), false);
    assertEquals(2, box.rows);
    assertEquals(1, box.nulls());
    assertEquals(1, box.nan);
    assertTrue(!box.hasRange());
    box.add(ColumnType.DOUBLE, ColumnType.DOUBLE.payloadOf(-0.0), false);
    assertTrue(box.hasRange());
    assertEquals(0, box.min);
    assertEquals(0, box.max);
  }
}
