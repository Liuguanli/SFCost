package io.github.liuguanli.sfcost.advisor.query;

import java.io.Serializable;
import java.util.Collections;
import java.util.List;

/** A weighted conjunctive query restricted to the two layout columns. */
public final class Query implements Serializable {
  private static final long serialVersionUID = 1L;

  public final double weight;
  public final String text;
  public final List<Conjunct> conjuncts;
  /** Predicates that cannot refute a unit on the layout columns; dropping them keeps V an upper bound. */
  public final List<String> ignored;

  public Query(double weight, String text, List<Conjunct> conjuncts, List<String> ignored) {
    if (!(weight >= 0) || Double.isInfinite(weight)) {
      throw new IllegalArgumentException("Query weight must be finite and non-negative: " + weight);
    }
    this.weight = weight;
    this.text = text;
    this.conjuncts = Collections.unmodifiableList(conjuncts);
    this.ignored = Collections.unmodifiableList(ignored);
  }
}
