package io.github.liuguanli.sfcost.advisor.writer;

/** How a layout method maps sorted rows to writer tasks. */
public enum Scope {
  /** Range-partitioned into T tasks and sorted within each task: one global order. */
  GLOBAL,
  /** Each input task sorts its own rows; no shuffle. */
  LOCAL,
  /** Range-partitioned into T tasks by key but not sorted within a task (Delta OPTIMIZE). */
  RANGE_UNSORTED,
  /** Rows are written in input order (no layout change). */
  AS_IS
}
