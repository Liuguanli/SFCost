package io.github.liuguanli.sfcost.advisor.query;

import java.io.Serializable;

/**
 * One range conjunct on a layout column, in ordinal space: {@code column >= bound} when
 * {@code lower}, otherwise {@code column <= bound}. Equality is two conjuncts.
 */
public final class Conjunct implements Serializable {
  private static final long serialVersionUID = 1L;

  public final int column;
  public final boolean lower;
  public final long bound;

  public Conjunct(int column, boolean lower, long bound) {
    if (column != 0 && column != 1) {
      throw new IllegalArgumentException("column must be 0 or 1");
    }
    this.column = column;
    this.lower = lower;
    this.bound = bound;
  }

  @Override
  public String toString() {
    return "c" + column + (lower ? " >= " : " <= ") + bound;
  }
}
