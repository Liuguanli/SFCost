package io.github.liuguanli.sfcost.advisor.sketch;

import io.github.liuguanli.sfcost.advisor.keys.Bits;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.List;

/**
 * Block boundaries in key space: block {@code i} holds keys in {@code [boundary(i-1),
 * boundary(i))}, so a key's block is the number of boundaries at or below it.
 */
public final class KeyBlocks implements Serializable {
  private static final long serialVersionUID = 1L;

  private final long[] hi;
  private final long[] mid;
  private final long[] lo;
  private final boolean exact;

  private KeyBlocks(List<long[]> boundaries, boolean exact) {
    int n = boundaries.size();
    hi = new long[n];
    mid = new long[n];
    lo = new long[n];
    for (int i = 0; i < n; i++) {
      long[] k = boundaries.get(i);
      hi[i] = k[0];
      mid[i] = k[1];
      lo[i] = k[2];
    }
    this.exact = exact;
  }

  /**
   * Builds boundaries from sample keys sorted ascending. A complete sample with at most {@code
   * maxBlocks} distinct keys gets one block per distinct key; otherwise boundaries are the
   * {@code i/maxBlocks} quantiles, deduplicated.
   */
  public static KeyBlocks fromSortedKeys(long[][] sorted, int maxBlocks, boolean complete) {
    if (maxBlocks < 1) {
      throw new IllegalArgumentException("maxBlocks must be >= 1");
    }
    int n = sorted.length;
    int distinct = n == 0 ? 0 : 1;
    for (int i = 1; i < n; i++) {
      if (Bits.compare(sorted[i], sorted[i - 1]) != 0) {
        distinct++;
      }
    }
    List<long[]> boundaries = new ArrayList<>();
    if (n == 0 || (complete && distinct <= maxBlocks)) {
      for (int i = 1; i < n; i++) {
        if (Bits.compare(sorted[i], sorted[i - 1]) != 0) {
          boundaries.add(sorted[i]);
        }
      }
      return new KeyBlocks(boundaries, complete);
    }
    long[] last = null;
    for (int i = 1; i < maxBlocks; i++) {
      long[] candidate = sorted[(int) ((long) i * n / maxBlocks)];
      if (last == null || Bits.compare(candidate, last) > 0) {
        boundaries.add(candidate);
        last = candidate;
      }
    }
    return new KeyBlocks(boundaries, false);
  }

  public int blocks() {
    return hi.length + 1;
  }

  /** True when every block holds exactly one distinct key of the (complete) data. */
  public boolean exact() {
    return exact;
  }

  public int blockOf(long[] key) {
    int low = 0;
    int high = hi.length;
    while (low < high) {
      int m = (low + high) >>> 1;
      int c = Long.compareUnsigned(hi[m], key[0]);
      if (c == 0) {
        c = Long.compareUnsigned(mid[m], key[1]);
        if (c == 0) {
          c = Long.compareUnsigned(lo[m], key[2]);
        }
      }
      if (c <= 0) {
        low = m + 1;
      } else {
        high = m;
      }
    }
    return low;
  }
}
