package io.github.liuguanli.sfcost.advisor.data;

/**
 * Order-preserving {@code long} ordinals in Spark SQL order.
 *
 * <p>Integers map to themselves. Doubles map to a hole-free ordinal: {@code -0.0} and {@code 0.0}
 * share ordinal 0, neighbouring doubles have neighbouring ordinals (so predecessor and successor
 * are {@code ord - 1} and {@code ord + 1}), and NaN is the largest value, as in Spark.
 */
public final class Ordinals {
  public static final long NAN_ORDINAL = ofDouble(Double.NaN);

  private Ordinals() {}

  public static long ofDouble(double value) {
    long bits = Double.doubleToLongBits(value);
    return bits >= 0 ? bits : (bits ^ Long.MAX_VALUE) + 1;
  }

  public static double toDouble(long ordinal) {
    return ordinal >= 0
        ? Double.longBitsToDouble(ordinal)
        : Double.longBitsToDouble((ordinal - 1) ^ Long.MAX_VALUE);
  }

  public static long of(ColumnType type, long payload) {
    return type.isFloating() ? ofDouble(Double.longBitsToDouble(payload)) : payload;
  }

  public static boolean isNaN(ColumnType type, long payload) {
    return type.isFloating() && Double.isNaN(Double.longBitsToDouble(payload));
  }

  /** Human-readable value of an ordinal, for logs and records. */
  public static String format(ColumnType type, long ordinal) {
    return type.isFloating() ? Double.toString(toDouble(ordinal)) : Long.toString(ordinal);
  }
}
