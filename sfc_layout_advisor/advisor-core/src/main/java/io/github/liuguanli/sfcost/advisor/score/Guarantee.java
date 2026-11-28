package io.github.liuguanli.sfcost.advisor.score;

/** What a candidate's score promises. */
public enum Guarantee {
  /**
   * {@code V_q} is at least the number of units a min/max reader keeps for each query, given the
   * writer spec: the key reproduces the engine's order and the unit row ranges are known.
   */
  UPPER_BOUND,
  /** The score ranks layouts but may under- or over-count (sampled bounds, byte-sized units). */
  ESTIMATE
}
