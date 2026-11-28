package io.github.liuguanli.sfcost.advisor;

import io.github.liuguanli.sfcost.advisor.json.Json;
import io.github.liuguanli.sfcost.advisor.keys.LayoutKind;
import io.github.liuguanli.sfcost.advisor.score.Guarantee;
import io.github.liuguanli.sfcost.advisor.writer.Scope;
import io.github.liuguanli.sfcost.advisor.writer.WriterSpec;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Score of one candidate: {@code Score = Σ_q ω_q V_q}, with what it guarantees. */
public final class CandidateResult implements Json.JsonValue {
  public final String id;
  public final String methodId;
  public final String phase;
  public final LayoutKind kind;
  public final Scope scope;
  /** Columns in configuration order. */
  public final List<String> columns;
  /** Key model id (curve order), or null for as-is. */
  public final String model;
  public final WriterSpec writer;
  /** Kept units per query. */
  public final long[] v;
  public final long units;
  public final double score;
  /** Score divided by the total query weight: kept units per (weighted) query. */
  public final double unitsPerQuery;
  public final Guarantee guarantee;
  public final boolean verified;
  public final boolean keyOrderExact;
  public final boolean unitsExact;
  public final boolean blocksExact;
  public final List<String> notes;

  CandidateResult(
      String id,
      String methodId,
      String phase,
      LayoutKind kind,
      Scope scope,
      List<String> columns,
      String model,
      WriterSpec writer,
      long[] v,
      long units,
      double score,
      double unitsPerQuery,
      Guarantee guarantee,
      boolean verified,
      boolean keyOrderExact,
      boolean unitsExact,
      boolean blocksExact,
      List<String> notes) {
    this.id = id;
    this.methodId = methodId;
    this.phase = phase;
    this.kind = kind;
    this.scope = scope;
    this.columns = Collections.unmodifiableList(new ArrayList<>(columns));
    this.model = model;
    this.writer = writer;
    this.v = v.clone();
    this.units = units;
    this.score = score;
    this.unitsPerQuery = unitsPerQuery;
    this.guarantee = guarantee;
    this.verified = verified;
    this.keyOrderExact = keyOrderExact;
    this.unitsExact = unitsExact;
    this.blocksExact = blocksExact;
    this.notes = Collections.unmodifiableList(new ArrayList<>(notes));
  }

  public boolean isAsIs() {
    return scope == Scope.AS_IS;
  }

  @Override
  public Object toJson() {
    Map<String, Object> m = new LinkedHashMap<>();
    m.put("id", id);
    m.put("method", methodId);
    m.put("phase", phase);
    m.put("kind", kind.name());
    m.put("scope", scope.name());
    m.put("columns", columns);
    if (model != null) {
      m.put("model", model);
    }
    m.put("writer", writer);
    m.put("score", score);
    m.put("unitsPerQuery", unitsPerQuery);
    m.put("units", units);
    m.put("guarantee", guarantee.name());
    m.put("verified", verified);
    m.put("keyOrderExact", keyOrderExact);
    m.put("unitsExact", unitsExact);
    m.put("blocksExact", blocksExact);
    List<Object> perQuery = new ArrayList<>();
    for (long x : v) {
      perQuery.add(x);
    }
    m.put("v", perQuery);
    m.put("notes", notes);
    return m;
  }
}
