package io.github.liuguanli.sfcost.advisor.sketch;

import java.io.Serializable;
import java.util.Arrays;

/**
 * Bottom-k row sample: keeps the {@code capacity} rows with the smallest hash priorities. Priorities
 * depend only on (seed, task, row index), so the merged sample is the same for any merge order.
 * When at most {@code capacity} rows were offered, the sample holds every row.
 */
public final class RowSample implements Serializable {
  private static final long serialVersionUID = 1L;
  private static final long GOLDEN = 0x9E3779B97F4A7C15L;

  private final int capacity;
  private int size;
  private long seen;
  private long[] priority = new long[0];
  private long[] a = new long[0];
  private long[] b = new long[0];
  /** Bit 0: a is null; bit 1: b is null. */
  private byte[] nulls = new byte[0];

  public RowSample(int capacity) {
    if (capacity < 1) {
      throw new IllegalArgumentException("Sample capacity must be >= 1");
    }
    this.capacity = capacity;
  }

  public static long mix(long z) {
    z = (z ^ (z >>> 30)) * 0xBF58476D1CE4E5B9L;
    z = (z ^ (z >>> 27)) * 0x94D049BB133111EBL;
    return z ^ (z >>> 31);
  }

  public static long priority(long seed, int task, long index) {
    return mix(mix(seed + GOLDEN * (task + 1L)) + GOLDEN * (index + 1));
  }

  public void offer(long prio, long va, boolean aNull, long vb, boolean bNull) {
    seen++;
    insert(prio, va, vb, (byte) ((aNull ? 1 : 0) | (bNull ? 2 : 0)));
  }

  public void merge(RowSample other) {
    for (int i = 0; i < other.size; i++) {
      insert(other.priority[i], other.a[i], other.b[i], other.nulls[i]);
    }
    seen += other.seen;
  }

  private void insert(long prio, long va, long vb, byte flags) {
    if (size < capacity) {
      ensure(size + 1);
      int i = size++;
      set(i, prio, va, vb, flags);
      siftUp(i);
    } else if (prio < priority[0]) {
      set(0, prio, va, vb, flags);
      siftDown(0);
    }
  }

  private void ensure(int n) {
    if (n <= priority.length) {
      return;
    }
    int grown = (int) Math.min(capacity, Math.max(n, Math.max(16L, priority.length * 2L)));
    priority = Arrays.copyOf(priority, grown);
    a = Arrays.copyOf(a, grown);
    b = Arrays.copyOf(b, grown);
    nulls = Arrays.copyOf(nulls, grown);
  }

  private void set(int i, long prio, long va, long vb, byte flags) {
    priority[i] = prio;
    a[i] = va;
    b[i] = vb;
    nulls[i] = flags;
  }

  private void swap(int i, int j) {
    long p = priority[i];
    priority[i] = priority[j];
    priority[j] = p;
    long x = a[i];
    a[i] = a[j];
    a[j] = x;
    x = b[i];
    b[i] = b[j];
    b[j] = x;
    byte f = nulls[i];
    nulls[i] = nulls[j];
    nulls[j] = f;
  }

  private void siftUp(int i) {
    while (i > 0) {
      int parent = (i - 1) >>> 1;
      if (priority[parent] >= priority[i]) {
        return;
      }
      swap(i, parent);
      i = parent;
    }
  }

  private void siftDown(int i) {
    while (true) {
      int left = 2 * i + 1;
      if (left >= size) {
        return;
      }
      int largest = left;
      int right = left + 1;
      if (right < size && priority[right] > priority[left]) {
        largest = right;
      }
      if (priority[i] >= priority[largest]) {
        return;
      }
      swap(i, largest);
      i = largest;
    }
  }

  /** Drops unused array capacity before the sample is serialized. */
  public void trim() {
    if (priority.length > size) {
      priority = Arrays.copyOf(priority, size);
      a = Arrays.copyOf(a, size);
      b = Arrays.copyOf(b, size);
      nulls = Arrays.copyOf(nulls, size);
    }
  }

  public int size() {
    return size;
  }

  public long seen() {
    return seen;
  }

  public int capacity() {
    return capacity;
  }

  /** True when the sample holds every offered row. */
  public boolean complete() {
    return seen == size;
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
}
