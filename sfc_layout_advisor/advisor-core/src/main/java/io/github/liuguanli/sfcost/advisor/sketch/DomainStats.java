package io.github.liuguanli.sfcost.advisor.sketch;

import io.github.liuguanli.sfcost.advisor.data.ColumnBox;
import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import java.io.Serializable;
import java.util.Arrays;

/**
 * Pass-1 statistics, built per task and merged: row count, per-column boxes, the non-empty input
 * tasks and a bottom-k row sample. The plan derives block boundaries (and Delta range bounds) from
 * it.
 */
public final class DomainStats implements Serializable {
  private static final long serialVersionUID = 2L;

  private final ColumnType typeA;
  private final ColumnType typeB;
  private final long seed;
  private long rows;
  private final ColumnBox boxA = new ColumnBox();
  private final ColumnBox boxB = new ColumnBox();
  /** Distinct tasks that added rows, ascending; stays small for large task indexes. */
  private int[] tasks = new int[0];
  private int lastTask = -1;
  private final RowSample sample;

  public DomainStats(ColumnType typeA, ColumnType typeB, int sampleSize, long seed) {
    this.typeA = typeA;
    this.typeB = typeB;
    this.seed = seed;
    this.sample = new RowSample(sampleSize);
  }

  /**
   * Adds the {@code index}-th row of input task {@code task}; values are payloads ({@link
   * ColumnType}).
   */
  public void add(int task, long index, long a, boolean aNull, long b, boolean bNull) {
    if (task < 0) {
      throw new IllegalArgumentException("Negative task index " + task);
    }
    rows++;
    boxA.add(typeA, a, aNull);
    boxB.add(typeB, b, bNull);
    if (task != lastTask) {
      int at = Arrays.binarySearch(tasks, task);
      if (at < 0) {
        at = -at - 1;
        int[] grown = new int[tasks.length + 1];
        System.arraycopy(tasks, 0, grown, 0, at);
        grown[at] = task;
        System.arraycopy(tasks, at, grown, at + 1, tasks.length - at);
        tasks = grown;
      }
      lastTask = task;
    }
    sample.offer(RowSample.priority(seed, task, index), a, aNull, b, bNull);
  }

  public DomainStats merge(DomainStats other) {
    if (other.typeA != typeA || other.typeB != typeB || other.seed != seed) {
      throw new IllegalArgumentException("Domain stats of different sessions");
    }
    rows += other.rows;
    boxA.merge(other.boxA);
    boxB.merge(other.boxB);
    tasks = union(tasks, other.tasks);
    sample.merge(other.sample);
    return this;
  }

  private static int[] union(int[] x, int[] y) {
    int[] out = new int[x.length + y.length];
    int i = 0;
    int j = 0;
    int n = 0;
    while (i < x.length || j < y.length) {
      int next;
      if (j == y.length || (i < x.length && x[i] < y[j])) {
        next = x[i++];
      } else if (i == x.length || y[j] < x[i]) {
        next = y[j++];
      } else {
        next = x[i++];
        j++;
      }
      out[n++] = next;
    }
    return Arrays.copyOf(out, n);
  }

  /** Call before returning the stats from a task to shrink its serialized form. */
  public DomainStats trim() {
    sample.trim();
    return this;
  }

  public long rows() {
    return rows;
  }

  public ColumnBox box(int column) {
    return column == 0 ? boxA : boxB;
  }

  public ColumnType type(int column) {
    return column == 0 ? typeA : typeB;
  }

  public RowSample sample() {
    return sample;
  }

  /** Number of distinct input tasks that added rows. */
  public int tasks() {
    return tasks.length;
  }
}
