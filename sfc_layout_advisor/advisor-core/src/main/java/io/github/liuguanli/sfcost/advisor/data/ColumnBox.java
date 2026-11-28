package io.github.liuguanli.sfcost.advisor.data;

import java.io.Serializable;

/**
 * Min/max statistics of one column over a set of rows, in ordinal space.
 *
 * <p>{@code min}/{@code max} range over non-null, non-NaN values. A box with {@code nonNull == 0}
 * is all-null; a box with {@code nan > 0} is never refuted on this column because Parquet readers
 * may ignore floating statistics that saw a NaN.
 */
public final class ColumnBox implements Serializable {
  private static final long serialVersionUID = 1L;

  public long rows;
  public long nonNull;
  public long nan;
  public long min = Long.MAX_VALUE;
  public long max = Long.MIN_VALUE;

  public void add(ColumnType type, long payload, boolean isNull) {
    rows++;
    if (isNull) {
      return;
    }
    nonNull++;
    if (Ordinals.isNaN(type, payload)) {
      nan++;
      return;
    }
    long ordinal = Ordinals.of(type, payload);
    if (ordinal < min) {
      min = ordinal;
    }
    if (ordinal > max) {
      max = ordinal;
    }
  }

  public void merge(ColumnBox other) {
    rows += other.rows;
    nonNull += other.nonNull;
    nan += other.nan;
    min = Math.min(min, other.min);
    max = Math.max(max, other.max);
  }

  public boolean hasRange() {
    return nonNull > nan;
  }

  public long nulls() {
    return rows - nonNull;
  }

  public ColumnBox copy() {
    ColumnBox box = new ColumnBox();
    box.merge(this);
    return box;
  }

  public void clear() {
    rows = 0;
    nonNull = 0;
    nan = 0;
    min = Long.MAX_VALUE;
    max = Long.MIN_VALUE;
  }
}
