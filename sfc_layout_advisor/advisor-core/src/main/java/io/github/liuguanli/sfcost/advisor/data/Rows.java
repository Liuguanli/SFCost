package io.github.liuguanli.sfcost.advisor.data;

import java.util.Arrays;

/** A growable batch of rows over the two layout columns, as payloads ({@link ColumnType}). */
public final class Rows {
  private long[] a = new long[16];
  private long[] b = new long[16];
  private byte[] nulls = new byte[16];
  private int size;

  public Rows add(long va, boolean aNull, long vb, boolean bNull) {
    if (size == a.length) {
      int n = size * 2;
      a = Arrays.copyOf(a, n);
      b = Arrays.copyOf(b, n);
      nulls = Arrays.copyOf(nulls, n);
    }
    a[size] = aNull ? 0 : va;
    b[size] = bNull ? 0 : vb;
    nulls[size] = (byte) ((aNull ? 1 : 0) | (bNull ? 2 : 0));
    size++;
    return this;
  }

  public int size() {
    return size;
  }

  public long a(int i) {
    return a[i];
  }

  public long b(int i) {
    return b[i];
  }

  public boolean aNull(int i) {
    return (nulls[i] & 1) != 0;
  }

  public boolean bNull(int i) {
    return (nulls[i] & 2) != 0;
  }

  /** Splits into {@code tasks} contiguous batches of nearly equal size. */
  public java.util.List<Rows> split(int tasks) {
    java.util.List<Rows> out = new java.util.ArrayList<>();
    for (int t = 0; t < tasks; t++) {
      int start = (int) ((long) size * t / tasks);
      int end = (int) ((long) size * (t + 1) / tasks);
      Rows part = new Rows();
      for (int i = start; i < end; i++) {
        part.add(a[i], aNull(i), b[i], bNull(i));
      }
      out.add(part);
    }
    return out;
  }
}
