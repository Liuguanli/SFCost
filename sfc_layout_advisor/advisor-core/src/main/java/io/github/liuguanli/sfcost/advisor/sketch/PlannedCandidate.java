package io.github.liuguanli.sfcost.advisor.sketch;

import io.github.liuguanli.sfcost.advisor.writer.Scope;
import io.github.liuguanli.sfcost.advisor.writer.WriterSpec;
import java.io.Serializable;
import java.util.Arrays;
import java.util.List;

/** A candidate as the sketch sees it: which key model, which scope, which writer. */
public final class PlannedCandidate implements Serializable {
  private static final long serialVersionUID = 1L;

  /** Candidate id: method id plus column order, e.g. {@code iceberg.rewrite.zorder[u,v]}. */
  public final String id;
  public final String methodId;
  /** Index into {@link SketchPlan#models()}, or -1 for {@link Scope#AS_IS}. */
  public final int model;
  public final Scope scope;
  public final WriterSpec writer;
  /** Columns in the order the engine configuration lists them. */
  public final List<String> columns;

  public PlannedCandidate(
      String methodId, int model, Scope scope, WriterSpec writer, String... columns) {
    this.methodId = methodId;
    this.model = model;
    this.scope = scope;
    this.writer = writer;
    this.columns = Arrays.asList(columns.clone());
    this.id = columns.length == 0 ? methodId : methodId + "[" + String.join(",", columns) + "]";
  }

  /** True when V is computed inside each task (per-task sort or input order). */
  public boolean evaluatedPerTask() {
    return scope == Scope.LOCAL || scope == Scope.AS_IS;
  }
}
