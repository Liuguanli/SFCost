package io.github.liuguanli.sfcost.advisor.sketch;

import io.github.liuguanli.sfcost.advisor.query.Workload;
import java.io.Serializable;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Everything pass 2 needs, built on the driver from the merged {@link DomainStats} and shipped to
 * the tasks: the workload, the key models with their block boundaries, and the candidates.
 */
public final class SketchPlan implements Serializable {
  private static final long serialVersionUID = 1L;

  private final Workload workload;
  private final List<LayoutModel> models;
  private final List<PlannedCandidate> candidates;
  /** Per model: a merged (global) block table is needed. */
  private final boolean[] globalTable;
  /** Per model: a per-task block table is needed. */
  private final boolean[] taskTable;

  public SketchPlan(Workload workload, List<LayoutModel> models, List<PlannedCandidate> candidates) {
    this.workload = workload;
    this.models = Collections.unmodifiableList(new ArrayList<>(models));
    this.candidates = Collections.unmodifiableList(new ArrayList<>(candidates));
    this.globalTable = new boolean[models.size()];
    this.taskTable = new boolean[models.size()];
    for (PlannedCandidate c : candidates) {
      if (c.model < 0) {
        continue;
      }
      switch (c.scope) {
        case GLOBAL:
        case RANGE_UNSORTED:
          globalTable[c.model] = true;
          break;
        case LOCAL:
          taskTable[c.model] = true;
          break;
        default:
          throw new IllegalArgumentException("AS_IS candidates have no key model: " + c.id);
      }
    }
  }

  public Workload workload() {
    return workload;
  }

  public List<LayoutModel> models() {
    return models;
  }

  public List<PlannedCandidate> candidates() {
    return candidates;
  }

  boolean needsGlobalTable(int model) {
    return globalTable[model];
  }

  boolean needsTaskTable(int model) {
    return taskTable[model];
  }

  /** A fresh accumulator for one task's rows. */
  public TaskSketch newTaskSketch() {
    return new TaskSketch(this);
  }
}
