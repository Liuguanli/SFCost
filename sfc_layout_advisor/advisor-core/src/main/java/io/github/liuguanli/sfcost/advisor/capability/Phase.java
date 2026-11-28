package io.github.liuguanli.sfcost.advisor.capability;

/** When a layout method runs. */
public enum Phase {
  /** While the data is written (bulk insert, ordered writes). */
  WRITE,
  /** On data already in the table (clustering, rewrite, OPTIMIZE). */
  MAINTENANCE
}
