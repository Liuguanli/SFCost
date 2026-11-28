package io.github.liuguanli.sfcost.advisor;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.liuguanli.sfcost.advisor.capability.Method;
import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import io.github.liuguanli.sfcost.advisor.data.Rows;
import io.github.liuguanli.sfcost.advisor.json.Json;
import io.github.liuguanli.sfcost.advisor.keys.Bits;
import io.github.liuguanli.sfcost.advisor.log.OperationLog;
import io.github.liuguanli.sfcost.advisor.query.Workload;
import io.github.liuguanli.sfcost.advisor.score.Guarantee;
import io.github.liuguanli.sfcost.advisor.sketch.LayoutModel;
import io.github.liuguanli.sfcost.advisor.writer.UnitLevel;
import io.github.liuguanli.sfcost.advisor.writer.WriterSpec;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

class AdviceSessionTest {
  static final String[] COLS = {"u", "v"};
  static final ColumnType[] TYPES = {ColumnType.INT, ColumnType.DOUBLE};

  /** Rows in random order with u in [0, 100) and v in [0, 50). */
  static List<Rows> data(int n, int tasks, long seed) {
    Random r = new Random(seed);
    Rows rows = new Rows();
    for (int i = 0; i < n; i++) {
      rows.add(r.nextInt(100), false, TYPES[1].payloadOf(r.nextInt(50)), false);
    }
    return rows.split(tasks);
  }

  static Workload uRanges() {
    StringBuilder text = new StringBuilder();
    for (int x = 0; x < 100; x += 10) {
      text.append("u >= ").append(x).append(" AND u < ").append(x + 5).append('\n');
    }
    return Workload.parseText(text.toString(), COLS, TYPES);
  }

  static AdvisorRequest.Builder iceberg() {
    return AdvisorRequest.builder()
        .system("iceberg", "1.12.0")
        .sparkVersion("3.5.5")
        .table("db.t")
        .workload(uRanges())
        .writer(new WriterSpec(1, 0, 50, UnitLevel.ROW_GROUP, true))
        .minImprovement(0);
  }

  private static List<String> events(List<String> lines) {
    List<String> out = new ArrayList<>();
    for (String line : lines) {
      out.add(((Map<?, ?>) Json.parse(line)).get("event").toString());
    }
    return out;
  }

  @Test
  void hudiCurveMethodsNeedSchemaPositions() {
    AdvisorRequest req =
        AdvisorRequest.builder().system("hudi", "1.2.1").workload(uRanges()).build();
    try (AdviceSession s = LayoutAdvisor.open(req, null)) {
      assertTrue(
          s.resolution().excluded.get("hudi.bulk_insert.zorder").contains("schemaPositions"));
      for (Method m : s.resolution().supported) {
        assertTrue(m.id.endsWith(".linear"), m.id);
      }
    }
  }

  @Test
  void hudiFieldMapDecidesTheCurveOrder() {
    for (int[] positions : new int[][] {{3, 1}, {1, 3}}) {
      AdvisorRequest req =
          AdvisorRequest.builder()
              .system("hudi", "1.2.1")
              .workload(uRanges())
              .hudi(positions)
              .allow("hudi.bulk_insert.zorder")
              .build();
      Decision d = LayoutAdvisor.adviseLocal(req, data(500, 2, 1), null);
      CandidateResult z = d.candidate("hudi.bulk_insert.zorder[u,v]");
      assertNotNull(z);
      // With 5 meta fields, u and v sit at positions 8 and 6 (or 6 and 8); Hudi visits them in
      // that order, so the curve's first dimension is the column with the smaller position.
      String expected = positions[0] == 3 ? "HUDI_ZORDER(v,u)" : "HUDI_ZORDER(u,v)";
      assertEquals(expected, z.model);
      assertEquals(Arrays.asList("u", "v"), z.columns);
    }
  }

  @Test
  void hudiClusteringCountsTheOperationMetaColumn() {
    // Positions 10 and 0: with 5 meta columns the buckets are 15 and 5 (v first); clustering with
    // _hoodie_operation shifts them to 0 and 6 (u first). bulk_insert never sorts that column.
    for (boolean operationField : new boolean[] {false, true}) {
      AdvisorRequest req =
          AdvisorRequest.builder()
              .system("hudi", "1.2.1")
              .workload(uRanges())
              .hudi(new int[] {10, 0})
              .hudiOperationMetadataField(operationField)
              .allow("hudi.bulk_insert.zorder")
              .allow("hudi.clustering.zorder")
              .build();
      Decision d = LayoutAdvisor.adviseLocal(req, data(300, 2, 5), null);
      assertEquals("HUDI_ZORDER(v,u)", d.candidate("hudi.bulk_insert.zorder[u,v]").model);
      assertEquals(
          operationField ? "HUDI_ZORDER(u,v)" : "HUDI_ZORDER(v,u)",
          d.candidate("hudi.clustering.zorder[u,v]").model);
    }
  }

  @Test
  void writeTimeMethodsWinTies() {
    Decision d = LayoutAdvisor.adviseLocal(iceberg().build(), data(1000, 1, 2), null);
    CandidateResult write = d.candidate("iceberg.write.ordered.linear[u,v]");
    CandidateResult rewrite = d.candidate("iceberg.rewrite.sort.linear[u,v]");
    assertEquals(write.score, rewrite.score);
    assertTrue(d.ranked.indexOf(write) < d.ranked.indexOf(rewrite));
    assertEquals("WRITE", d.chosen.phase);
    assertEquals(Guarantee.UPPER_BOUND, d.chosen.guarantee);
    assertTrue(d.chosen.score < d.asIs.score);
    for (int i = 1; i < d.ranked.size(); i++) {
      assertTrue(d.ranked.get(i - 1).score <= d.ranked.get(i).score);
    }
  }

  @Test
  void keepsTheLayoutBelowTheThreshold() {
    Decision d =
        LayoutAdvisor.adviseLocal(iceberg().minImprovement(1.0).build(), data(1000, 2, 3), null);
    assertTrue(d.chosen.isAsIs());
    assertTrue(d.reason.contains("only"), d.reason);
    assertEquals("as_is", d.config.methodId);
    assertEquals("as_is", d.record.get("method"));
    assertEquals("0.000000", d.record.get("improvement"));
  }

  @Test
  void recordDescribesTheDecision() {
    AdvisorRequest req = iceberg().build();
    OperationLog log = OperationLog.inMemory();
    try (AdviceSession s = LayoutAdvisor.open(req, log)) {
      Decision d = s.adviseLocal(data(800, 2, 4));
      assertEquals(d.decisionId, d.record.get("decision-id"));
      assertEquals(log.session(), d.record.get("session"));
      assertEquals("iceberg", d.record.get("system"));
      assertEquals("3.5.5", d.record.get("spark-version"));
      assertEquals(d.chosen.id, d.record.get("candidate"));
      assertEquals(req.workload.sha256(), d.record.get("workload-sha256"));
      assertEquals("800", d.record.get("rows"));
      assertEquals(Long.toString(d.chosen.units), d.record.get("units"));
      WriterSpec.fromJson((Map<?, ?>) Json.parse(d.record.get("writer")));
      s.recordApplied(d, true, Collections.singletonMap("files", 4));
      Map<?, ?> last = (Map<?, ?>) Json.parse(log.lines().get(log.lines().size() - 1));
      assertEquals("apply", last.get("event"));
      assertEquals(d.decisionId, last.get("decisionId"));
      assertEquals(Boolean.TRUE, last.get("success"));
      assertEquals(4L, last.get("files"));
    }
    // A caller-provided log stays open after the session.
    log.event("after");
    assertEquals("after", events(log.lines()).get(log.lines().size() - 1));
  }

  @Test
  void logsEveryStepToTheFile(@TempDir Path dir) throws Exception {
    Path file = dir.resolve("logs/ops.jsonl");
    AdvisorRequest req = iceberg().logFile(file.toString()).build();
    Decision first = LayoutAdvisor.adviseLocal(req, data(300, 3, 5), null);
    List<String> lines = Files.readAllLines(file, StandardCharsets.UTF_8);
    List<String> events = events(lines);
    assertEquals("session.open", events.get(0));
    assertEquals("capability.resolve", events.get(1));
    assertEquals("plan.domain", events.get(2));
    assertTrue(events.indexOf("plan.candidates") > events.lastIndexOf("plan.model"));
    assertEquals(first.ranked.size(), Collections.frequency(events, "score.candidate"));
    assertEquals(Arrays.asList("decision", "emit"), events.subList(events.size() - 2, events.size()));
    for (int i = 0; i < lines.size(); i++) {
      Map<?, ?> line = (Map<?, ?>) Json.parse(lines.get(i));
      assertEquals((long) i + 1, line.get("seq"));
      assertEquals(first.record.get("session"), line.get("session"));
    }
    // The session closed its own log; a second run appends a new session.
    LayoutAdvisor.adviseLocal(req, data(300, 3, 6), null);
    List<String> both = Files.readAllLines(file, StandardCharsets.UTF_8);
    assertTrue(both.size() > lines.size());
    assertFalse(both.get(lines.size()).contains(first.record.get("session")));
  }

  @Test
  void decideNeedsAPlanAndRequestsRoundTrip() {
    AdvisorRequest req =
        iceberg()
            .catalog("local")
            .tableBytes(1000L)
            .hudi(new int[] {2, 7})
            .hudiOperationMetadataField(true)
            .deny("iceberg.rewrite.zorder")
            .writerOverride("iceberg.rewrite.sort.linear", new WriterSpec(3, 10, 5, UnitLevel.FILE, false))
            .logFile("ops.jsonl")
            .build();
    try (AdviceSession s = LayoutAdvisor.open(req, OperationLog.inMemory())) {
      assertThrows(IllegalStateException.class, () -> s.decide(null));
    }
    String json = Json.write(req);
    AdvisorRequest back = AdvisorRequest.fromJson((Map<?, ?>) Json.parse(json));
    assertEquals(json, Json.write(back));
  }

  @Test
  void emptyInputKeepsTheLayout() {
    Decision d = LayoutAdvisor.adviseLocal(iceberg().build(), new ArrayList<>(), null);
    assertTrue(d.chosen.isAsIs());
    assertEquals("0", d.record.get("rows"));
  }

  @Test
  void exposesTheModelOfEachCandidate() {
    try (AdviceSession s = LayoutAdvisor.open(iceberg().build(), OperationLog.inMemory())) {
      assertEquals(null, s.sketchPlan());
      Decision d = s.adviseLocal(data(600, 2, 7));
      assertNotNull(s.sketchPlan());
      assertEquals(null, s.modelOf(d.asIs));
      for (CandidateResult c : d.ranked) {
        if (!c.isAsIs()) {
          assertEquals(c.model, s.modelOf(c).id);
        }
      }
      long[] lo = new long[3];
      long[] hi = new long[3];
      // u is the first sort column of LEX(u,v): a smaller u gives a smaller key.
      LayoutModel lex = s.modelOf(find(d, "iceberg.rewrite.sort.linear[u,v]"));
      lex.key(3, false, TYPES[1].payloadOf(40), false, lo);
      lex.key(4, false, TYPES[1].payloadOf(1), false, hi);
      assertTrue(Bits.compare(lo, hi) < 0);
    }
  }

  private static CandidateResult find(Decision d, String id) {
    for (CandidateResult c : d.ranked) {
      if (c.id.equals(id)) {
        return c;
      }
    }
    throw new AssertionError(id);
  }
}
