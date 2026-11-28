package io.github.liuguanli.sfcost.advisor.keys;

/** A concrete sort key: the curve plus the engine whose encoding it reproduces. */
public enum LayoutKind {
  AS_IS(CurveFamily.NONE, "none"),
  LINEAR(CurveFamily.LINEAR, "spark-sql"),
  HUDI_ZORDER(CurveFamily.ZORDER, "hudi"),
  HUDI_HILBERT(CurveFamily.HILBERT, "hudi"),
  ICEBERG_ZORDER(CurveFamily.ZORDER, "iceberg"),
  ICEBERG_HILBERT(CurveFamily.HILBERT, "iceberg"),
  DELTA_ZORDER(CurveFamily.ZORDER, "delta"),
  DELTA_HILBERT(CurveFamily.HILBERT, "delta");

  private final CurveFamily family;
  private final String encoding;

  LayoutKind(CurveFamily family, String encoding) {
    this.family = family;
    this.encoding = encoding;
  }

  public CurveFamily family() {
    return family;
  }

  /** Whose value encoding the key reproduces. */
  public String encoding() {
    return encoding;
  }

  public boolean usesRangeIds() {
    return this == DELTA_ZORDER || this == DELTA_HILBERT;
  }
}
