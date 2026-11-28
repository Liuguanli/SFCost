package io.github.liuguanli.sfcost.advisor.sketch;

import io.github.liuguanli.sfcost.advisor.data.ColumnBox;
import java.io.Serializable;
import java.util.Arrays;

/**
 * Per-block row counts and column boxes for one key model: block {@code i} holds the rows whose key
 * lies in {@code [boundary(i), boundary(i+1))}. Built from all rows, so a block box is exact even
 * when the boundaries come from a sample.
 */
public final class BlockTable implements Serializable {
  private static final long serialVersionUID = 1L;

  private final long[] count;
  private final long[] nonNullA;
  private final long[] nanA;
  private final long[] minA;
  private final long[] maxA;
  private final long[] nonNullB;
  private final long[] nanB;
  private final long[] minB;
  private final long[] maxB;

  public BlockTable(int blocks) {
    count = new long[blocks];
    nonNullA = new long[blocks];
    nanA = new long[blocks];
    minA = filled(blocks, Long.MAX_VALUE);
    maxA = filled(blocks, Long.MIN_VALUE);
    nonNullB = new long[blocks];
    nanB = new long[blocks];
    minB = filled(blocks, Long.MAX_VALUE);
    maxB = filled(blocks, Long.MIN_VALUE);
  }

  private static long[] filled(int n, long value) {
    long[] a = new long[n];
    Arrays.fill(a, value);
    return a;
  }

  public int blocks() {
    return count.length;
  }

  public long count(int block) {
    return count[block];
  }

  /** Adds a row whose columns are given as ordinals with null and NaN flags. */
  public void add(
      int block, boolean aNull, boolean aNaN, long ordA, boolean bNull, boolean bNaN, long ordB) {
    count[block]++;
    if (!aNull) {
      nonNullA[block]++;
      if (aNaN) {
        nanA[block]++;
      } else {
        if (ordA < minA[block]) {
          minA[block] = ordA;
        }
        if (ordA > maxA[block]) {
          maxA[block] = ordA;
        }
      }
    }
    if (!bNull) {
      nonNullB[block]++;
      if (bNaN) {
        nanB[block]++;
      } else {
        if (ordB < minB[block]) {
          minB[block] = ordB;
        }
        if (ordB > maxB[block]) {
          maxB[block] = ordB;
        }
      }
    }
  }

  public void merge(BlockTable other) {
    if (other.count.length != count.length) {
      throw new IllegalArgumentException("Block tables of different plans");
    }
    for (int i = 0; i < count.length; i++) {
      count[i] += other.count[i];
      nonNullA[i] += other.nonNullA[i];
      nanA[i] += other.nanA[i];
      minA[i] = Math.min(minA[i], other.minA[i]);
      maxA[i] = Math.max(maxA[i], other.maxA[i]);
      nonNullB[i] += other.nonNullB[i];
      nanB[i] += other.nanB[i];
      minB[i] = Math.min(minB[i], other.minB[i]);
      maxB[i] = Math.max(maxB[i], other.maxB[i]);
    }
  }

  /** Unions block {@code i} into the hull boxes {@code a} and {@code b}. */
  public void unionInto(int i, ColumnBox a, ColumnBox b) {
    a.rows += count[i];
    a.nonNull += nonNullA[i];
    a.nan += nanA[i];
    a.min = Math.min(a.min, minA[i]);
    a.max = Math.max(a.max, maxA[i]);
    b.rows += count[i];
    b.nonNull += nonNullB[i];
    b.nan += nanB[i];
    b.min = Math.min(b.min, minB[i]);
    b.max = Math.max(b.max, maxB[i]);
  }

  /** {@code prefix[i]} is the number of rows in blocks before {@code i}; length is blocks + 1. */
  public long[] prefix() {
    long[] p = new long[count.length + 1];
    for (int i = 0; i < count.length; i++) {
      p[i + 1] = p[i] + count[i];
    }
    return p;
  }

  public long rows() {
    long n = 0;
    for (long c : count) {
      n += c;
    }
    return n;
  }

  public int nonEmptyBlocks() {
    int n = 0;
    for (long c : count) {
      if (c > 0) {
        n++;
      }
    }
    return n;
  }
}
