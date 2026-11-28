package io.github.liuguanli.sfcost.advisor.keys;

import java.io.Serializable;
import java.util.Arrays;

/**
 * Spark {@code RangePartitioner} bounds for one column, in ordinal space, as used by Delta's
 * {@code range_partition_id(col, numRanges)}: nulls are excluded from sampling and fall in range 0;
 * a value's range id is the number of bounds strictly below it.
 */
public final class RangeBounds implements Serializable {
  private static final long serialVersionUID = 1L;

  private final long[] bounds;

  private RangeBounds(long[] bounds) {
    this.bounds = bounds;
  }

  public static RangeBounds of(long... bounds) {
    long[] copy = bounds.clone();
    for (int i = 1; i < copy.length; i++) {
      if (copy[i] <= copy[i - 1]) {
        throw new IllegalArgumentException("Bounds must be strictly increasing");
      }
    }
    return new RangeBounds(copy);
  }

  /**
   * Port of {@code RangePartitioner.determineBounds} with unit weights, i.e. when every non-null
   * value is a sampling candidate (Spark samples all rows when there are at most {@code
   * sampleSizeHint * partitions} of them).
   *
   * @param sortedOrdinals non-null ordinals in ascending order
   */
  public static RangeBounds determine(long[] sortedOrdinals, int requestedPartitions) {
    int candidates = sortedOrdinals.length;
    if (requestedPartitions <= 1 || candidates == 0) {
      return new RangeBounds(new long[0]);
    }
    int partitions = Math.min(requestedPartitions, candidates);
    double step = (double) candidates / partitions;
    double cumWeight = 0.0;
    double target = step;
    long[] out = new long[partitions - 1];
    int j = 0;
    boolean hasPrevious = false;
    long previous = 0;
    for (int i = 0; i < candidates && j < partitions - 1; i++) {
      long key = sortedOrdinals[i];
      cumWeight += 1.0;
      if (cumWeight >= target) {
        if (!hasPrevious || key > previous) {
          out[j++] = key;
          target += step;
          hasPrevious = true;
          previous = key;
        }
      }
    }
    return new RangeBounds(Arrays.copyOf(out, j));
  }

  public int rangeId(long ordinal, boolean isNull) {
    if (isNull) {
      return 0;
    }
    int lo = 0;
    int hi = bounds.length;
    while (lo < hi) {
      int mid = (lo + hi) >>> 1;
      if (bounds[mid] < ordinal) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return lo;
  }

  public int size() {
    return bounds.length;
  }

  public long bound(int i) {
    return bounds[i];
  }
}
