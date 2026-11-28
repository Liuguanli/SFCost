package io.github.liuguanli.sfcost.advisor.sketch;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import io.github.liuguanli.sfcost.advisor.keys.Bits;
import io.github.liuguanli.sfcost.advisor.keys.RangeBounds;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.ObjectOutputStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Random;
import org.junit.jupiter.api.Test;

class SketchPartsTest {
  private static long[] sampleKeys(RowSample s) {
    long[] out = new long[s.size()];
    for (int i = 0; i < s.size(); i++) {
      out[i] = s.a(i) * 1_000_003L + s.b(i);
    }
    Arrays.sort(out);
    return out;
  }

  @Test
  void bottomKSampleIsIndependentOfMergeOrder() {
    int tasks = 6;
    List<RowSample> parts = new ArrayList<>();
    for (int t = 0; t < tasks; t++) {
      RowSample s = new RowSample(50);
      for (int i = 0; i < 40 + 10 * t; i++) {
        s.offer(RowSample.priority(9, t, i), t, false, i, i % 7 == 0);
      }
      parts.add(s);
    }
    RowSample forward = new RowSample(50);
    for (RowSample p : parts) {
      forward.merge(p);
    }
    List<RowSample> shuffled = new ArrayList<>(parts);
    Collections.shuffle(shuffled, new Random(1));
    RowSample other = new RowSample(50);
    for (RowSample p : shuffled) {
      other.merge(p);
    }
    assertArrayEquals(sampleKeys(forward), sampleKeys(other));
    assertEquals(50, forward.size());
    assertFalse(forward.complete());

    RowSample small = new RowSample(100);
    for (int i = 0; i < 30; i++) {
      small.offer(RowSample.priority(9, 0, i), i, i % 3 == 0, -i, false);
    }
    assertTrue(small.complete());
    assertEquals(30, small.size());
  }

  @Test
  void keyBlocksAssignKeysToOrderedBlocks() {
    Random r = new Random(4);
    long[][] keys = new long[500][];
    for (int i = 0; i < keys.length; i++) {
      keys[i] = new long[] {0, r.nextInt(3), r.nextLong()};
    }
    Arrays.sort(keys, Bits::compare);
    for (boolean complete : new boolean[] {true, false}) {
      for (int maxBlocks : new int[] {1, 7, 64, 1000}) {
        KeyBlocks blocks = KeyBlocks.fromSortedKeys(keys, maxBlocks, complete);
        assertTrue(blocks.blocks() <= Math.max(maxBlocks, 1) || complete);
        int previous = 0;
        for (long[] k : keys) {
          int b = blocks.blockOf(k);
          assertTrue(b >= previous, "blocks follow key order");
          assertTrue(b < blocks.blocks());
          previous = b;
        }
        assertEquals(complete && maxBlocks >= keys.length, blocks.exact());
      }
    }
    KeyBlocks empty = KeyBlocks.fromSortedKeys(new long[0][], 8, false);
    assertEquals(1, empty.blocks());
    assertEquals(0, empty.blockOf(new long[] {1, 2, 3}));
  }

  @Test
  void equalKeysNeverStraddleBlocks() {
    long[][] keys = new long[100][];
    for (int i = 0; i < keys.length; i++) {
      keys[i] = new long[] {0, 0, i / 10};
    }
    KeyBlocks blocks = KeyBlocks.fromSortedKeys(keys, 4, false);
    for (int i = 1; i < keys.length; i++) {
      if (keys[i][2] == keys[i - 1][2]) {
        assertEquals(blocks.blockOf(keys[i - 1]), blocks.blockOf(keys[i]));
      }
    }
  }

  /** Line-by-line port of Spark's RangePartitioner.determineBounds and getPartition. */
  private static long[] sparkBounds(long[] sorted, int requested) {
    int partitions = Math.min(requested, sorted.length);
    double sumWeights = sorted.length;
    double step = sumWeights / partitions;
    double cumWeight = 0;
    double target = step;
    List<Long> bounds = new ArrayList<>();
    Long previous = null;
    int i = 0;
    int j = 0;
    while (i < sorted.length && j < partitions - 1) {
      cumWeight += 1.0f;
      if (cumWeight >= target) {
        if (previous == null || sorted[i] > previous) {
          bounds.add(sorted[i]);
          target += step;
          j++;
          previous = sorted[i];
        }
      }
      i++;
    }
    long[] out = new long[bounds.size()];
    for (int k = 0; k < out.length; k++) {
      out[k] = bounds.get(k);
    }
    return out;
  }

  @Test
  void rangeBoundsMatchSparkDetermineBounds() {
    Random r = new Random(8);
    for (int trial = 0; trial < 300; trial++) {
      int n = r.nextInt(400);
      int distinct = 1 + r.nextInt(500);
      long[] values = new long[n];
      for (int i = 0; i < n; i++) {
        values[i] = r.nextInt(distinct) - distinct / 2;
      }
      Arrays.sort(values);
      int partitions = 1 + r.nextInt(64);
      RangeBounds bounds = RangeBounds.determine(values, partitions);
      long[] expected = partitions <= 1 || n == 0 ? new long[0] : sparkBounds(values, partitions);
      assertEquals(expected.length, bounds.size());
      for (int k = 0; k < expected.length; k++) {
        assertEquals(expected[k], bounds.bound(k));
      }
      for (long v : values) {
        int naive = 0;
        while (naive < expected.length && v > expected[naive]) {
          naive++;
        }
        assertEquals(naive, bounds.rangeId(v, false));
      }
      assertEquals(0, bounds.rangeId(123, true));
    }
  }

  @Test
  void domainStatsCountDistinctTasksCompactly() throws IOException {
    DomainStats x = new DomainStats(ColumnType.INT, ColumnType.LONG, 8, 1);
    for (int i = 0; i < 5; i++) {
      x.add(1_000_000, i, i, false, i, false);
    }
    x.add(7, 0, 1, false, 2, true);
    x.add(1_000_000, 5, 3, false, 4, false);
    DomainStats y = new DomainStats(ColumnType.INT, ColumnType.LONG, 8, 1);
    y.add(7, 1, 5, false, 6, false);
    y.add(3, 0, 5, true, 6, false);
    DomainStats empty = new DomainStats(ColumnType.INT, ColumnType.LONG, 8, 1);
    assertEquals(2, x.tasks());
    assertEquals(0, empty.tasks());
    DomainStats merged = x.merge(empty).merge(y).trim();
    assertEquals(3, merged.tasks());
    assertEquals(9, merged.rows());
    ByteArrayOutputStream bytes = new ByteArrayOutputStream();
    try (ObjectOutputStream out = new ObjectOutputStream(bytes)) {
      out.writeObject(merged);
    }
    assertTrue(bytes.size() < 4096, "serialized size " + bytes.size());
  }
}
