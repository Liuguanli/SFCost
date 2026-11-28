package io.github.liuguanli.sfcost.advisor.score;

import io.github.liuguanli.sfcost.advisor.data.ColumnBox;
import io.github.liuguanli.sfcost.advisor.query.Workload;
import io.github.liuguanli.sfcost.advisor.sketch.BlockTable;
import io.github.liuguanli.sfcost.advisor.writer.WriterSpec;

/**
 * Block-box bound (Theorem block_box in the paper). Rows sorted by a key fill blocks in order, so a
 * unit covering ranks {@code [x, y)} contains only rows of the blocks overlapping that range. The
 * union of those block boxes contains the unit's box; any query it refutes also refutes the unit.
 * Hence {@code V_q} computed from the hulls is at least the number of units a min/max reader keeps.
 */
public final class Scorer {
  private Scorer() {}

  /**
   * Sorted scope: the table's rows are split evenly over {@code spec.tasks} tasks in rank order,
   * and each task is cut into units. Adds the kept-unit counts to {@code v}; returns the number of
   * units.
   */
  public static long sorted(BlockTable table, WriterSpec spec, Workload workload, long[] v) {
    long[] prefix = table.prefix();
    long rows = prefix[prefix.length - 1];
    int blocks = table.blocks();
    ColumnBox ha = new ColumnBox();
    ColumnBox hb = new ColumnBox();
    int[] cursor = {0};
    long[] units = {0};
    for (int t = 0; t < spec.tasks; t++) {
      long taskStart = spec.taskStart(rows, t);
      long taskEnd = spec.taskStart(rows, t + 1);
      spec.forEachUnit(
          taskEnd - taskStart,
          (start, end) -> {
            long x = taskStart + start;
            long y = taskStart + end;
            while (prefix[cursor[0] + 1] <= x) {
              cursor[0]++;
            }
            ha.clear();
            hb.clear();
            for (int j = cursor[0]; j < blocks && prefix[j] < y; j++) {
              if (table.count(j) > 0) {
                table.unionInto(j, ha, hb);
              }
            }
            Refutation.count(workload, ha, hb, 1, v);
            units[0]++;
          });
    }
    return units[0];
  }

  /**
   * Range-partitioned but unsorted scope: every unit of a task may hold any row of the task, so
   * each unit gets the task's hull.
   */
  public static long rangeUnsorted(BlockTable table, WriterSpec spec, Workload workload, long[] v) {
    long[] prefix = table.prefix();
    long rows = prefix[prefix.length - 1];
    int blocks = table.blocks();
    ColumnBox ha = new ColumnBox();
    ColumnBox hb = new ColumnBox();
    int cursor = 0;
    long units = 0;
    for (int t = 0; t < spec.tasks; t++) {
      long x = spec.taskStart(rows, t);
      long y = spec.taskStart(rows, t + 1);
      if (y == x) {
        continue;
      }
      while (prefix[cursor + 1] <= x) {
        cursor++;
      }
      ha.clear();
      hb.clear();
      for (int j = cursor; j < blocks && prefix[j] < y; j++) {
        if (table.count(j) > 0) {
          table.unionInto(j, ha, hb);
        }
      }
      long taskUnits = spec.unitsIn(y - x);
      Refutation.count(workload, ha, hb, taskUnits, v);
      units += taskUnits;
    }
    return units;
  }
}
