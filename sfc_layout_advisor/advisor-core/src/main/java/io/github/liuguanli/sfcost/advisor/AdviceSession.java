package io.github.liuguanli.sfcost.advisor;

import io.github.liuguanli.sfcost.advisor.capability.CapabilityRegistry;
import io.github.liuguanli.sfcost.advisor.capability.ColumnOrder;
import io.github.liuguanli.sfcost.advisor.capability.Method;
import io.github.liuguanli.sfcost.advisor.capability.Resolution;
import io.github.liuguanli.sfcost.advisor.data.ColumnBox;
import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import io.github.liuguanli.sfcost.advisor.data.Ordinals;
import io.github.liuguanli.sfcost.advisor.data.Rows;
import io.github.liuguanli.sfcost.advisor.emit.Emitters;
import io.github.liuguanli.sfcost.advisor.emit.LayoutConfig;
import io.github.liuguanli.sfcost.advisor.json.Json;
import io.github.liuguanli.sfcost.advisor.keys.Bits;
import io.github.liuguanli.sfcost.advisor.keys.HudiFieldOrder;
import io.github.liuguanli.sfcost.advisor.keys.KeyModel;
import io.github.liuguanli.sfcost.advisor.keys.KeyModels;
import io.github.liuguanli.sfcost.advisor.keys.LayoutKind;
import io.github.liuguanli.sfcost.advisor.keys.RangeBounds;
import io.github.liuguanli.sfcost.advisor.log.OperationLog;
import io.github.liuguanli.sfcost.advisor.query.Query;
import io.github.liuguanli.sfcost.advisor.query.Workload;
import io.github.liuguanli.sfcost.advisor.record.DecisionRecord;
import io.github.liuguanli.sfcost.advisor.score.Guarantee;
import io.github.liuguanli.sfcost.advisor.score.Scorer;
import io.github.liuguanli.sfcost.advisor.sketch.BlockTable;
import io.github.liuguanli.sfcost.advisor.sketch.DomainStats;
import io.github.liuguanli.sfcost.advisor.sketch.KeyBlocks;
import io.github.liuguanli.sfcost.advisor.sketch.LayoutModel;
import io.github.liuguanli.sfcost.advisor.sketch.PlannedCandidate;
import io.github.liuguanli.sfcost.advisor.sketch.RowSample;
import io.github.liuguanli.sfcost.advisor.sketch.SketchPlan;
import io.github.liuguanli.sfcost.advisor.sketch.TaskSketch;
import io.github.liuguanli.sfcost.advisor.writer.Scope;
import io.github.liuguanli.sfcost.advisor.writer.UnitLevel;
import io.github.liuguanli.sfcost.advisor.writer.WriterSpec;
import java.time.Clock;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.UUID;

/**
 * One advice session, driven in three steps that map onto any engine's two scans of the data:
 *
 * <ol>
 *   <li>pass 1: every task fills {@link #newDomainStats()}; merge them and call {@link #plan};
 *   <li>pass 2: every task fills {@link SketchPlan#newTaskSketch()} and finishes it; merge them;
 *   <li>{@link #decide} scores the candidates, picks one, emits its configuration and record.
 * </ol>
 *
 * Every step is written to the {@link OperationLog}.
 */
public final class AdviceSession implements AutoCloseable {
  private static final String AS_IS = "as_is";

  private final AdvisorRequest request;
  private final OperationLog log;
  private final boolean ownsLog;
  private final Clock clock;
  private Resolution resolution;
  private SketchPlan plan;
  private DomainStats domain;
  private final List<Method> candidateMethods = new ArrayList<>();

  AdviceSession(
      AdvisorRequest request,
      CapabilityRegistry registry,
      OperationLog log,
      boolean ownsLog,
      Clock clock) {
    this.request = request;
    this.log = log;
    this.ownsLog = ownsLog;
    this.clock = clock;
    Map<String, String> components = request.components;
    Resolution r =
        registry
            .with(request.extraMethods)
            .resolve(
                request.system,
                request.systemVersion,
                components,
                request.phase,
                request.allow,
                request.deny);
    for (Method m : new ArrayList<>(r.supported)) {
      if (!Emitters.knownEmitters().contains(m.emitter)) {
        r = r.exclude(m.id, "unknown emitter '" + m.emitter + "'");
      } else if (m.layout == LayoutKind.AS_IS) {
        r = r.exclude(m.id, "as-is is always a candidate");
      } else if (m.order == ColumnOrder.HUDI_FIELD_MAP && request.hudiSchemaPositions == null) {
        r = r.exclude(
            m.id, "needs hudi.schemaPositions: Hudi orders the curve by schema position");
      } else if (m.order == ColumnOrder.NONE) {
        r = r.exclude(m.id, "column order NONE is not supported for two-column layouts");
      }
    }
    this.resolution = r;
    log.event("session.open", "request", request);
    log.event("capability.resolve", "resolution", resolution);
  }

  public AdvisorRequest request() {
    return request;
  }

  public Resolution resolution() {
    return resolution;
  }

  public OperationLog log() {
    return log;
  }

  /** Key models and candidates of the last {@link #plan}, or null before planning. */
  public SketchPlan sketchPlan() {
    return plan;
  }

  /** Key model a scored candidate sorts by, or null for the as-is layout or before planning. */
  public LayoutModel modelOf(CandidateResult candidate) {
    if (plan == null || candidate.model == null) {
      return null;
    }
    for (LayoutModel m : plan.models()) {
      if (m.id.equals(candidate.model)) {
        return m;
      }
    }
    return null;
  }

  /** Closes the log if the session created it. */
  @Override
  public void close() {
    if (ownsLog) {
      log.close();
    }
  }

  /** Runs both passes over in-memory input tasks, each a batch of rows in task order. */
  public Decision adviseLocal(List<Rows> tasks) {
    DomainStats domain = newDomainStats();
    for (int t = 0; t < tasks.size(); t++) {
      Rows rows = tasks.get(t);
      DomainStats stats = newDomainStats();
      for (int i = 0; i < rows.size(); i++) {
        stats.add(t, i, rows.a(i), rows.aNull(i), rows.b(i), rows.bNull(i));
      }
      domain.merge(stats.trim());
    }
    SketchPlan p = plan(domain);
    TaskSketch merged = null;
    for (Rows rows : tasks) {
      TaskSketch sketch = p.newTaskSketch();
      for (int i = 0; i < rows.size(); i++) {
        sketch.add(rows.a(i), rows.aNull(i), rows.b(i), rows.bNull(i));
      }
      sketch.finish();
      merged = merged == null ? sketch : merged.merge(sketch);
    }
    return decide(merged == null ? p.newTaskSketch().finish() : merged);
  }

  /** Pass-1 accumulator for one task. */
  public DomainStats newDomainStats() {
    return new DomainStats(
        request.type(0), request.type(1), request.sampleSize, request.seed);
  }

  /** Builds the key models and candidates from the merged pass-1 statistics. */
  public SketchPlan plan(DomainStats merged) {
    this.domain = merged;
    RowSample sample = merged.sample();
    boolean complete = sample.complete();
    Map<String, Object> d = new LinkedHashMap<>();
    d.put("rows", merged.rows());
    d.put("inputTasks", merged.tasks());
    d.put("sample", sample.size());
    d.put("sampleComplete", complete);
    d.put(request.column(0), boxJson(merged.box(0), request.type(0)));
    d.put(request.column(1), boxJson(merged.box(1), request.type(1)));
    log.event("plan.domain", d);

    List<LayoutModel> models = new ArrayList<>();
    Map<String, Integer> modelIndex = new HashMap<>();
    List<PlannedCandidate> candidates = new ArrayList<>();
    candidateMethods.clear();
    candidates.add(
        new PlannedCandidate(
            AS_IS, -1, Scope.AS_IS, request.writerFor(AS_IS), request.column(0), request.column(1)));
    candidateMethods.add(null);
    String c0 = request.column(0);
    String c1 = request.column(1);
    for (Method m : resolution.supported) {
      WriterSpec spec = request.writerFor(m.id);
      if (m.order == ColumnOrder.HUDI_FIELD_MAP) {
        int meta =
            HudiFieldOrder.metaColumns(
                "hudi.clustering".equals(m.emitter), request.hudiOperationMetadataField);
        boolean swap =
            HudiFieldOrder.swapsConfigOrder(
                request.hudiSchemaPositions[0], request.hudiSchemaPositions[1], meta);
        int model = model(m.layout, swap, merged, models, modelIndex);
        candidates.add(new PlannedCandidate(m.id, model, m.scope, spec, c0, c1));
        candidateMethods.add(m);
      } else {
        for (boolean swap : new boolean[] {false, true}) {
          int model = model(m.layout, swap, merged, models, modelIndex);
          String[] cols = swap ? new String[] {c1, c0} : new String[] {c0, c1};
          candidates.add(new PlannedCandidate(m.id, model, m.scope, spec, cols));
          candidateMethods.add(m);
        }
      }
    }
    this.plan = new SketchPlan(request.workload, models, candidates);
    List<Object> ids = new ArrayList<>();
    for (PlannedCandidate c : candidates) {
      ids.add(c.id);
    }
    log.event("plan.candidates", "candidates", ids);
    return plan;
  }

  private int model(
      LayoutKind kind,
      boolean swap,
      DomainStats merged,
      List<LayoutModel> models,
      Map<String, Integer> index) {
    String key = kind + "|" + swap;
    Integer existing = index.get(key);
    if (existing != null) {
      return existing;
    }
    int first = swap ? 1 : 0;
    int second = 1 - first;
    ColumnType t0 = request.type(first);
    ColumnType t1 = request.type(second);
    RowSample sample = merged.sample();
    boolean complete = sample.complete();
    RangeBounds r0 = null;
    RangeBounds r1 = null;
    boolean keyExact = true;
    String note = null;
    if (kind.usesRangeIds()) {
      r0 = rangeBounds(merged, first);
      r1 = rangeBounds(merged, second);
      long limit =
          Math.min((long) request.deltaSampleSizePerPartition * request.deltaRangeIdMax, 1_000_000L);
      keyExact =
          complete && merged.box(first).nonNull <= limit && merged.box(second).nonNull <= limit;
      if (!keyExact) {
        note =
            "Delta samples range bounds itself; with more than "
                + limit
                + " non-null values or an incomplete sample the range ids are approximate.";
      }
    }
    KeyModel keys =
        KeyModels.create(
            kind, t0, t1, r0, r1, KeyModels.deltaHilbertBits(request.deltaRangeIdMax));
    int n = sample.size();
    long[][] sampled = new long[n][];
    for (int i = 0; i < n; i++) {
      long[] k = new long[3];
      if (swap) {
        keys.key(sample.b(i), sample.bNull(i), sample.a(i), sample.aNull(i), k);
      } else {
        keys.key(sample.a(i), sample.aNull(i), sample.b(i), sample.bNull(i), k);
      }
      sampled[i] = k;
    }
    Arrays.sort(sampled, Bits::compare);
    KeyBlocks blocks = KeyBlocks.fromSortedKeys(sampled, request.maxBlocks, complete);
    LayoutModel model =
        new LayoutModel(
            LayoutModel.id(kind, request.column(first), request.column(second)),
            kind,
            swap,
            keys,
            blocks,
            keyExact,
            note);
    models.add(model);
    index.put(key, models.size() - 1);
    Map<String, Object> e = new LinkedHashMap<>();
    e.put("model", model.id);
    e.put("blocks", blocks.blocks());
    e.put("blocksExact", blocks.exact());
    e.put("keyOrderExact", keyExact);
    if (r0 != null) {
      e.put("rangeBounds", Arrays.asList(r0.size(), r1.size()));
    }
    if (note != null) {
      e.put("note", note);
    }
    log.event("plan.model", e);
    return models.size() - 1;
  }

  private RangeBounds rangeBounds(DomainStats merged, int column) {
    RowSample s = merged.sample();
    ColumnType type = merged.type(column);
    long[] ords = new long[s.size()];
    int n = 0;
    for (int i = 0; i < s.size(); i++) {
      boolean isNull = column == 0 ? s.aNull(i) : s.bNull(i);
      if (!isNull) {
        ords[n++] = Ordinals.of(type, column == 0 ? s.a(i) : s.b(i));
      }
    }
    long[] sorted = Arrays.copyOf(ords, n);
    Arrays.sort(sorted);
    return RangeBounds.determine(sorted, request.deltaRangeIdMax);
  }

  /** Scores all candidates on the merged pass-2 sketch and decides. */
  public Decision decide(TaskSketch merged) {
    if (plan == null) {
      throw new IllegalStateException("Call plan() before decide()");
    }
    if (!merged.finished()) {
      throw new IllegalStateException("Finish and merge the task sketches first");
    }
    Map<String, Object> mergedEvent = new LinkedHashMap<>();
    mergedEvent.put("rows", merged.rows());
    mergedEvent.put("tasks", merged.tasks());
    if (merged.files() >= 0) {
      mergedEvent.put("files", merged.files());
    }
    log.event("sketch.merge", mergedEvent);
    Workload workload = request.workload;
    List<Query> queries = workload.queries();
    double totalWeight = workload.totalWeight();
    // After TaskSketch.startFile the as-is layout is the table's existing files.
    int existingFiles = merged.files();
    List<CandidateResult> results = new ArrayList<>();
    for (int ci = 0; ci < plan.candidates().size(); ci++) {
      PlannedCandidate c = plan.candidates().get(ci);
      Method method = candidateMethods.get(ci);
      boolean existing = c.scope == Scope.AS_IS && existingFiles >= 0;
      long[] v;
      long units;
      if (c.evaluatedPerTask()) {
        v = merged.perTaskV(ci);
        units = merged.perTaskUnits(ci);
        if (existing && c.writer.level == UnitLevel.FILE) {
          units += merged.countFiles(workload, v);
        }
      } else {
        v = new long[queries.size()];
        BlockTable table = merged.table(c.model);
        if (table == null) {
          units = 0;
        } else if (c.scope == Scope.GLOBAL) {
          units = Scorer.sorted(table, c.writer, workload, v);
        } else {
          units = Scorer.rangeUnsorted(table, c.writer, workload, v);
        }
      }
      double score = 0;
      for (int q = 0; q < queries.size(); q++) {
        score += queries.get(q).weight * v[q];
      }
      LayoutModel model = c.model < 0 ? null : plan.models().get(c.model);
      boolean verified = method == null || resolution.verified(method);
      boolean keyExact = model == null || model.keyOrderExact;
      boolean unitsExact =
          existing
              ? c.writer.level == UnitLevel.FILE
              : c.writer.rowsExact && (c.evaluatedPerTask() || c.writer.tasks == 1);
      boolean blocksExact = model == null || model.blocks().exact();
      List<String> notes = new ArrayList<>();
      if (!verified) {
        notes.add(
            "Key and configuration not verified for "
                + request.system
                + " "
                + request.systemVersion
                + (method.verified == null ? "" : " (verified: " + method.verified + ")"));
      }
      if (model != null && model.note != null) {
        notes.add(model.note);
      }
      if (existing) {
        notes.add(
            c.writer.level == UnitLevel.FILE
                ? "As-is: the table's " + existingFiles + " existing files, measured by the scan."
                : "As-is: the table's "
                    + existingFiles
                    + " existing files, assuming row groups of "
                    + c.writer.rowsPerRowGroup
                    + " rows.");
      } else {
        if (!c.writer.rowsExact) {
          notes.add("Units are cut by bytes in the engine; rows per file/row group are estimates.");
        }
        if (!c.evaluatedPerTask() && c.writer.tasks > 1) {
          notes.add("T>1: the engine samples task boundaries, so unit positions are approximate.");
        }
        if (c.evaluatedPerTask()) {
          notes.add("Assumes the write tasks see the same rows as the advisor's tasks.");
        }
      }
      Guarantee guarantee =
          verified && keyExact && unitsExact ? Guarantee.UPPER_BOUND : Guarantee.ESTIMATE;
      CandidateResult r =
          new CandidateResult(
              c.id,
              c.methodId,
              method == null ? "AS_IS" : method.phase.name(),
              method == null ? LayoutKind.AS_IS : method.layout,
              c.scope,
              c.columns,
              model == null ? null : model.id,
              c.writer,
              v,
              units,
              score,
              totalWeight > 0 ? score / totalWeight : 0,
              guarantee,
              verified,
              keyExact,
              unitsExact,
              blocksExact,
              notes);
      results.add(r);
      log.event("score.candidate", "candidate", r);
    }
    results.sort(RANKING);
    CandidateResult asIs = null;
    CandidateResult best = null;
    for (CandidateResult r : results) {
      if (r.isAsIs()) {
        if (asIs == null) {
          asIs = r;
        }
      } else if (best == null) {
        best = r;
      }
    }
    CandidateResult chosen;
    String reason;
    double improvement = best == null || asIs.score <= 0 ? 0 : 1 - best.score / asIs.score;
    if (best == null) {
      chosen = asIs;
      reason = "No layout method is supported for this system and version.";
    } else if (asIs.score <= 0) {
      chosen = asIs;
      reason = "The as-is layout already keeps no units for the workload.";
    } else if (improvement >= request.minImprovement) {
      chosen = best;
      reason =
          String.format(
              Locale.ROOT,
              "%s scores %.6g vs %.6g as-is: %.1f%% fewer kept units (threshold %.1f%%).",
              best.id,
              best.score,
              asIs.score,
              100 * improvement,
              100 * request.minImprovement);
    } else {
      chosen = asIs;
      reason =
          String.format(
              Locale.ROOT,
              "Best method %s improves the as-is score by only %.1f%% (threshold %.1f%%).",
              best.id,
              100 * improvement,
              100 * request.minImprovement);
    }
    String decisionId = UUID.randomUUID().toString();
    String timestamp = clock.instant().toString();
    DecisionRecord record =
        record(decisionId, timestamp, chosen, asIs, chosen == asIs ? 0 : improvement, merged);
    Emitters.Context ctx =
        new Emitters.Context(
            request.table,
            request.catalog,
            chosen.columns,
            chosen.writer.tasks,
            request.tableBytes,
            record,
            request.deltaRangeIdMax,
            request.deltaSampleSizePerPartition);
    LayoutConfig config =
        chosen.isAsIs()
            ? Emitters.asIs(request.system, ctx)
            : Emitters.emit(candidateMethods.get(indexOf(chosen.id)), ctx);
    Map<String, Object> stats = new LinkedHashMap<>();
    stats.put("rows", merged.rows());
    stats.put("inputTasks", merged.tasks());
    if (merged.files() >= 0) {
      stats.put("existingFiles", merged.files());
    }
    stats.put("queries", queries.size());
    stats.put("totalWeight", totalWeight);
    stats.put("sample", domain == null ? 0 : domain.sample().size());
    stats.put("sampleComplete", domain != null && domain.sample().complete());
    List<Object> models = new ArrayList<>();
    for (LayoutModel m : plan.models()) {
      Map<String, Object> e = new LinkedHashMap<>();
      e.put("model", m.id);
      e.put("blocks", m.blocks().blocks());
      e.put("blocksExact", m.blocks().exact());
      e.put("keyOrderExact", m.keyOrderExact);
      models.add(e);
    }
    stats.put("models", models);
    Decision decision =
        new Decision(
            decisionId, timestamp, results, chosen, asIs, reason, config, record, resolution, stats);
    log.event(
        "decision",
        "decisionId", decisionId,
        "chosen", chosen.id,
        "reason", reason,
        "score", chosen.score,
        "asIsScore", asIs.score,
        "guarantee", chosen.guarantee.name());
    log.event("emit", "config", config, "record", record);
    return decision;
  }

  /** Logs that the caller applied (or failed to apply) the configuration. */
  public void recordApplied(Decision decision, boolean success, Map<String, ?> details) {
    Map<String, Object> e = new LinkedHashMap<>();
    e.put("decisionId", decision.decisionId);
    e.put("method", decision.chosen.methodId);
    e.put("success", success);
    if (details != null) {
      e.putAll(details);
    }
    log.event("apply", e);
  }

  private int indexOf(String candidateId) {
    for (int i = 0; i < plan.candidates().size(); i++) {
      if (plan.candidates().get(i).id.equals(candidateId)) {
        return i;
      }
    }
    throw new IllegalStateException("Unknown candidate " + candidateId);
  }

  private DecisionRecord record(
      String decisionId,
      String timestamp,
      CandidateResult chosen,
      CandidateResult asIs,
      double improvement,
      TaskSketch merged) {
    Map<String, String> p = new LinkedHashMap<>();
    p.put("decision-id", decisionId);
    p.put("timestamp", timestamp);
    p.put("session", log.session());
    p.put("system", request.system);
    p.put("system-version", request.systemVersion);
    request.components.forEach((k, v) -> p.put(k.toLowerCase(Locale.ROOT) + "-version", v));
    p.put("table", request.table);
    p.put("method", chosen.methodId);
    p.put("candidate", chosen.id);
    p.put("kind", chosen.kind.name());
    p.put("columns", String.join(",", chosen.columns));
    p.put("scope", chosen.scope.name());
    p.put("score", Double.toString(chosen.score));
    p.put("as-is-score", Double.toString(asIs.score));
    p.put("improvement", String.format(Locale.ROOT, "%.6f", improvement));
    p.put("guarantee", chosen.guarantee.name());
    p.put("workload-sha256", request.workload.sha256());
    p.put("queries", Integer.toString(request.workload.queries().size()));
    p.put("rows", Long.toString(merged.rows()));
    p.put("units", Long.toString(chosen.units));
    p.put("writer", Json.write(chosen.writer));
    return new DecisionRecord(p);
  }

  private static Map<String, Object> boxJson(ColumnBox box, ColumnType type) {
    Map<String, Object> m = new LinkedHashMap<>();
    m.put("nulls", box.nulls());
    m.put("nan", box.nan);
    if (box.hasRange()) {
      m.put("min", Ordinals.format(type, box.min));
      m.put("max", Ordinals.format(type, box.max));
    }
    return m;
  }

  private static int phaseRank(String phase) {
    switch (phase) {
      case "AS_IS":
        return 0;
      case "WRITE":
        return 1;
      default:
        return 2;
    }
  }

  /** Lower score first; ties: upper bounds, then as-is/write/maintenance, simpler curves, id. */
  static final Comparator<CandidateResult> RANKING =
      Comparator.comparingDouble((CandidateResult r) -> r.score)
          .thenComparing(r -> r.guarantee)
          .thenComparingInt(r -> phaseRank(r.phase))
          .thenComparingInt(r -> r.kind.family().ordinal())
          .thenComparing(r -> r.id);
}
