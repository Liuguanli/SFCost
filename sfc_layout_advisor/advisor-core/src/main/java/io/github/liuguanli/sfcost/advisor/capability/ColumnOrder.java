package io.github.liuguanli.sfcost.advisor.capability;

/** How the configured column order maps to the key's column order. */
public enum ColumnOrder {
  /** The key follows the configured order, so both orders are candidates. */
  ANY,
  /**
   * Hudi space curves: the curve order follows the columns' positions in the written schema (see
   * {@code HudiFieldOrder}), whatever the configured order.
   */
  HUDI_FIELD_MAP,
  /** The order is irrelevant (no key). */
  NONE
}
