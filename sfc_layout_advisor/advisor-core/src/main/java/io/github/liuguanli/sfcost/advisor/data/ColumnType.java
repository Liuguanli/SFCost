package io.github.liuguanli.sfcost.advisor.data;

import java.util.Locale;

/**
 * Physical type of a layout column.
 *
 * <p>Row values travel as a {@code long} payload plus a null flag: integer types carry the value
 * itself, floating types carry {@code Double.doubleToRawLongBits} of the (widened) value. Raw bits
 * are kept because some engines (Hudi) key on them, including NaN payloads.
 */
public enum ColumnType {
  INT,
  LONG,
  FLOAT,
  DOUBLE;

  public boolean isFloating() {
    return this == FLOAT || this == DOUBLE;
  }

  public long payloadOf(double value) {
    if (isFloating()) {
      double widened = this == FLOAT ? (double) (float) value : value;
      return Double.doubleToRawLongBits(widened);
    }
    return (long) value;
  }

  /** Parses a literal without the precision loss of going through {@code double}. */
  public long parsePayload(String text) {
    String t = text.trim();
    switch (this) {
      case INT:
        return Integer.parseInt(t);
      case LONG:
        return Long.parseLong(t);
      default:
        return payloadOf(Double.parseDouble(t));
    }
  }

  public static ColumnType parse(String text) {
    switch (text.trim().toLowerCase(Locale.ROOT)) {
      case "int":
      case "integer":
      case "int32":
        return INT;
      case "long":
      case "bigint":
      case "int64":
        return LONG;
      case "float":
      case "real":
      case "float32":
        return FLOAT;
      case "double":
      case "float64":
        return DOUBLE;
      default:
        throw new IllegalArgumentException("Unsupported column type: " + text);
    }
  }
}
