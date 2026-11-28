package io.github.liuguanli.sfcost.advisor.keys;

import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import io.github.liuguanli.sfcost.advisor.data.Ordinals;

/**
 * Per-column encodings that engines feed into their sort keys, ported from the engine sources.
 * Every method takes a payload ({@code ColumnType}) and a null flag.
 */
public final class EngineEncodings {
  private static final long ABS_MASK = 0x7FFFFFFFFFFFFFFFL;
  private static final long INF_BITS = 0x7FF0000000000000L;
  private static final long CANONICAL_NAN = 0x7FF8000000000000L;

  private EngineEncodings() {}

  /** Spark SQL ascending order, nulls first: returns the ordinal; callers handle the null flag. */
  public static long ordinal(ColumnType type, long payload) {
    return Ordinals.of(type, payload);
  }

  /**
   * Hudi {@code SpaceCurveSortingHelper.mapColumnValueTo8Bytes} as an unsigned 64-bit value
   * ({@code BinaryUtil.longTo8Byte}, {@code intTo8Byte}, {@code doubleTo8Byte}). Nulls map to the
   * type's maximum value.
   */
  public static long hudiZOrder(ColumnType type, long payload, boolean isNull) {
    switch (type) {
      case LONG:
        return (isNull ? Long.MAX_VALUE : payload) ^ Long.MIN_VALUE;
      case INT: {
        int v = isNull ? Integer.MAX_VALUE : (int) payload;
        return (v ^ 0x80000000) & 0xFFFFFFFFL;
      }
      case FLOAT:
        return hudiDoubleTo8Byte(
            isNull ? Double.doubleToRawLongBits((double) Float.MAX_VALUE) : payload);
      case DOUBLE:
        return hudiDoubleTo8Byte(isNull ? Double.doubleToRawLongBits(Double.MAX_VALUE) : payload);
      default:
        throw new IllegalArgumentException("Unsupported type " + type);
    }
  }

  /** {@code BinaryUtil.doubleTo8Byte}: raw bits; positive flips the sign bit, negative flips all. */
  static long hudiDoubleTo8Byte(long raw) {
    boolean nan = (raw & ABS_MASK) > INF_BITS;
    boolean zero = (raw & ABS_MASK) == 0;
    if (nan || zero) {
      return raw;
    }
    return raw > 0 ? raw ^ Long.MIN_VALUE : ~raw;
  }

  /**
   * Hudi {@code SpaceCurveSortingHelper.mapColumnValueToLong}: the Hilbert coordinate. Nulls map to
   * {@code Long.MAX_VALUE}; floating values use {@code Double.doubleToLongBits}.
   */
  public static long hudiHilbert(ColumnType type, long payload, boolean isNull) {
    if (isNull) {
      return Long.MAX_VALUE;
    }
    if (type.isFloating()) {
      return (payload & ABS_MASK) > INF_BITS ? CANONICAL_NAN : payload;
    }
    return payload;
  }

  /**
   * Iceberg {@code ZOrderByteUtils} ordered bytes as an unsigned 64-bit value; nulls are eight zero
   * bytes ({@code SparkZOrderUDF.PRIMITIVE_EMPTY}).
   */
  public static long icebergOrdered(ColumnType type, long payload, boolean isNull) {
    if (isNull) {
      return 0L;
    }
    if (type.isFloating()) {
      long bits = (payload & ABS_MASK) > INF_BITS ? CANONICAL_NAN : payload;
      return bits ^ ((bits >> 63) | Long.MIN_VALUE);
    }
    return payload ^ Long.MIN_VALUE;
  }
}
