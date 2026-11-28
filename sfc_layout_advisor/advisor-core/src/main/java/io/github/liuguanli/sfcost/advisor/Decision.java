package io.github.liuguanli.sfcost.advisor;

import io.github.liuguanli.sfcost.advisor.capability.Resolution;
import io.github.liuguanli.sfcost.advisor.emit.LayoutConfig;
import io.github.liuguanli.sfcost.advisor.json.Json;
import io.github.liuguanli.sfcost.advisor.record.DecisionRecord;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Outcome of an advice session: ranked candidates, the choice, its configuration and record. */
public final class Decision implements Json.JsonValue {
  public final String decisionId;
  public final String timestamp;
  /** All candidates, best first (as-is included). */
  public final List<CandidateResult> ranked;
  public final CandidateResult chosen;
  /** The as-is baseline. */
  public final CandidateResult asIs;
  public final String reason;
  public final LayoutConfig config;
  public final DecisionRecord record;
  public final Resolution resolution;
  public final Map<String, Object> stats;

  Decision(
      String decisionId,
      String timestamp,
      List<CandidateResult> ranked,
      CandidateResult chosen,
      CandidateResult asIs,
      String reason,
      LayoutConfig config,
      DecisionRecord record,
      Resolution resolution,
      Map<String, Object> stats) {
    this.decisionId = decisionId;
    this.timestamp = timestamp;
    this.ranked = Collections.unmodifiableList(new ArrayList<>(ranked));
    this.chosen = chosen;
    this.asIs = asIs;
    this.reason = reason;
    this.config = config;
    this.record = record;
    this.resolution = resolution;
    this.stats = Collections.unmodifiableMap(new LinkedHashMap<>(stats));
  }

  public CandidateResult candidate(String id) {
    for (CandidateResult c : ranked) {
      if (c.id.equals(id)) {
        return c;
      }
    }
    return null;
  }

  @Override
  public Object toJson() {
    Map<String, Object> m = new LinkedHashMap<>();
    m.put("decisionId", decisionId);
    m.put("timestamp", timestamp);
    m.put("chosen", chosen.id);
    m.put("reason", reason);
    m.put("config", config);
    m.put("record", record);
    m.put("ranked", ranked);
    m.put("resolution", resolution);
    m.put("stats", stats);
    return m;
  }

  @Override
  public String toString() {
    return Json.pretty(toJson());
  }
}
