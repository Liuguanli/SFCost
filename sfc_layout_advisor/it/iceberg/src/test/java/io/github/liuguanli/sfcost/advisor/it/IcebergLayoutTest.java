package io.github.liuguanli.sfcost.advisor.it;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import io.github.liuguanli.sfcost.advisor.AdviceSession;
import io.github.liuguanli.sfcost.advisor.AdvisorRequest;
import io.github.liuguanli.sfcost.advisor.Decision;
import io.github.liuguanli.sfcost.advisor.LayoutAdvisor;
import io.github.liuguanli.sfcost.advisor.log.OperationLog;
import io.github.liuguanli.sfcost.advisor.score.Guarantee;
import io.github.liuguanli.sfcost.advisor.sketch.LayoutModel;
import io.github.liuguanli.sfcost.advisor.spark.LayoutChecks;
import io.github.liuguanli.sfcost.advisor.spark.ParquetUnits;
import io.github.liuguanli.sfcost.advisor.spark.SparkLayoutAdvisor;
import io.github.liuguanli.sfcost.advisor.spark.SparkTestSupport;
import io.github.liuguanli.sfcost.advisor.writer.UnitLevel;
import io.github.liuguanli.sfcost.advisor.writer.WriterSpec;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;

/**
 * Iceberg 1.12 on Spark 4.1 (Spark 3.5 with profile spark35): every Iceberg method the advisor
 * verifies is applied as emitted, and the data files Iceberg writes are checked against the
 * advisor's key model and score.
 */
class IcebergLayoutTest {
  @TempDir static Path warehouse;
  private static SparkSession spark;

  @BeforeAll
  static void start() {
    Map<String, String> conf = new LinkedHashMap<>();
    conf.put(
        "spark.sql.extensions",
        "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions");
    conf.put("spark.sql.catalog.local", "org.apache.iceberg.spark.SparkCatalog");
    conf.put("spark.sql.catalog.local.type", "hadoop");
    conf.put("spark.sql.catalog.local.warehouse", warehouse.toUri().toString());
    spark = SparkTestSupport.start("iceberg-it", false, conf);
  }

  @AfterAll
  static void stop() {
    SparkTestSupport.stop(spark);
  }

  /** 3000 rows in 4 input partitions, in id order (random in u and v). */
  private static Dataset<Row> data() {
    return SparkTestSupport.withColumns(spark.range(0, 3000, 1, 4));
  }

  /** Unpartitioned table whose Parquet row groups hold 100 rows. */
  private static String create(String name) {
    String table = "local.db." + name;
    spark.sql("DROP TABLE IF EXISTS " + table);
    spark.sql(
        "CREATE TABLE "
            + table
            + " (id BIGINT, u INT, v DOUBLE, w BIGINT, s STRING) USING iceberg"
            + " TBLPROPERTIES ('write.parquet.row-group-size-bytes'='1')");
    return table;
  }

  private static List<String> files(String table) {
    List<String> out = new ArrayList<>();
    for (Row r : spark.sql("SELECT file_path FROM " + table + ".files").collectAsList()) {
      out.add(r.getString(0));
    }
    Collections.sort(out);
    return out;
  }

  private static Map<String, String> properties(String table) {
    Map<String, String> out = new HashMap<>();
    for (Row r : spark.sql("SHOW TBLPROPERTIES " + table).collectAsList()) {
      out.put(r.getString(0), r.getString(1));
    }
    return out;
  }

  private static Map<String, String> lastSnapshotSummary(String table) {
    Row r =
        spark
            .sql("SELECT summary FROM " + table + ".snapshots ORDER BY committed_at DESC LIMIT 1")
            .first();
    return r.getJavaMap(0);
  }

  private static AdvisorRequest.Builder request(
      String table, Dataset<Row> data, String method, int tasks) {
    return SparkTestSupport.request("iceberg", data.schema())
        .table(table)
        .catalog("local")
        .writer(new WriterSpec(tasks, 0, 100, UnitLevel.ROW_GROUP, true))
        .allow(method)
        .minImprovement(0);
  }

  private static void assertRecorded(String table, Decision d) {
    Map<String, String> props = properties(table);
    assertEquals(d.decisionId, props.get("sfc.layout.decision-id"), props.toString());
    assertEquals(d.chosen.methodId, props.get("sfc.layout.method"), props.toString());
  }

  private static void assertApplied(OperationLog log) {
    Map<?, ?> applied = SparkTestSupport.lastEvent(log.lines(), "apply");
    assertNotNull(applied, "apply event");
    assertEquals(Boolean.TRUE, applied.get("success"), applied.toString());
  }

  private static void assertBound(AdvisorRequest req, Decision d, List<ParquetUnits> files) {
    assertEquals(Guarantee.UPPER_BOUND, d.chosen.guarantee, d.chosen.notes.toString());
    assertEquals(Collections.emptyList(), LayoutChecks.violations(req, d, files));
  }

  @ParameterizedTest(name = "T={0}")
  @ValueSource(ints = {1, 4})
  void writeOrderedWritesOneSortedRangePerTask(int tasks) throws Exception {
    String table = create("ordered_" + tasks);
    Dataset<Row> data = data();
    AdvisorRequest req = request(table, data, "iceberg.write.ordered.linear", tasks).build();
    OperationLog log = OperationLog.inMemory();
    try (AdviceSession session = LayoutAdvisor.open(req, log)) {
      Decision d = SparkLayoutAdvisor.advise(data, session);
      assertEquals("iceberg.write.ordered.linear", d.chosen.methodId);
      LayoutModel model = session.modelOf(d.chosen);
      // AQE is on by default in Spark; the emitted settings must still give T ranges.
      spark.conf().set("spark.sql.adaptive.enabled", "true");
      try (SparkLayoutAdvisor.Applied applied = SparkLayoutAdvisor.apply(spark, session, d)) {
        data.writeTo(table).options(applied.writeOptions()).append();
      } finally {
        spark.conf().set("spark.sql.adaptive.enabled", "false");
      }
      assertApplied(log);
      List<ParquetUnits> files = SparkTestSupport.parquetUnits(files(table), req);
      Map<String, Object> r = LayoutChecks.report("iceberg", req, d, model, files);
      assertEquals(tasks, files.size(), r.toString());
      assertEquals(0, r.get("unsortedFiles"), r.toString());
      assertNull(r.get("overlap"), r.toString());
      assertRecorded(table, d);
      assertEquals(d.decisionId, lastSnapshotSummary(table).get("sfc.layout.decision-id"));
      if (tasks == 1) {
        assertBound(req, d, files);
      }
    }
  }

  @Test
  void writeLocallyOrderedSortsEachInputTask() throws Exception {
    String table = create("locally_ordered");
    Dataset<Row> data = data();
    AdvisorRequest req =
        request(table, data, "iceberg.write.locally_ordered.linear", 4).build();
    OperationLog log = OperationLog.inMemory();
    try (AdviceSession session = LayoutAdvisor.open(req, log)) {
      Decision d = SparkLayoutAdvisor.advise(data, session);
      assertEquals("iceberg.write.locally_ordered.linear", d.chosen.methodId);
      LayoutModel model = session.modelOf(d.chosen);
      try (SparkLayoutAdvisor.Applied applied = SparkLayoutAdvisor.apply(spark, session, d)) {
        data.writeTo(table).options(applied.writeOptions()).append();
      }
      assertApplied(log);
      List<ParquetUnits> files = SparkTestSupport.parquetUnits(files(table), req);
      Map<String, Object> r = LayoutChecks.report("iceberg", req, d, model, files);
      assertEquals(SparkTestSupport.partitions(data), files.size(), r.toString());
      assertEquals(0, r.get("unsortedFiles"), r.toString());
      // Each task sorts its own random rows, so the files' key ranges interleave.
      assertNotNull(r.get("overlap"), r.toString());
      assertRecorded(table, d);
      // Scored per input task, so the bound holds with T > 1.
      assertBound(req, d, files);
    }
  }

  @ParameterizedTest(name = "{0} T={1}")
  @CsvSource({
    "iceberg.rewrite.sort.linear, 1",
    "iceberg.rewrite.sort.linear, 4",
    "iceberg.rewrite.zorder, 1",
    "iceberg.rewrite.zorder, 4",
    "iceberg.rewrite.hilbert, 1",
    "iceberg.rewrite.hilbert, 4"
  })
  void rewriteClustersTheWholeTable(String method, int tasks) throws Exception {
    // hilbert(...) sort orders need Iceberg's Spark 4.1+ runtime.
    assumeTrue(SparkTestSupport.supported("iceberg", method), method + " not offered here");
    String table = create(method.substring("iceberg.".length()).replace('.', '_') + "_" + tasks);
    data().writeTo(table).append();
    List<String> before = files(table);
    assertEquals(4, before.size());
    long bytes = SparkTestSupport.bytes(before);
    Dataset<Row> current = spark.table(table);
    AdvisorRequest req = request(table, current, method, tasks).tableBytes(bytes).build();
    OperationLog log = OperationLog.inMemory();
    try (AdviceSession session = LayoutAdvisor.open(req, log)) {
      // The as-is layout is the 4 existing files, cut into their 100-row row groups.
      Decision d = SparkLayoutAdvisor.adviseTable(current, session);
      List<ParquetUnits> old = SparkTestSupport.parquetUnits(before, req);
      assertEquals(LayoutChecks.units(old, UnitLevel.ROW_GROUP), d.asIs.units);
      assertArrayEquals(LayoutChecks.kept(req.workload, old, UnitLevel.ROW_GROUP), d.asIs.v);
      assertEquals(4, d.stats.get("existingFiles"));
      assertEquals(method, d.chosen.methodId);
      LayoutModel model = session.modelOf(d.chosen);
      try (SparkLayoutAdvisor.Applied applied = SparkLayoutAdvisor.apply(spark, session, d)) {
        assertTrue(applied.writeOptions().isEmpty());
      }
      assertApplied(log);
      List<ParquetUnits> files = SparkTestSupport.parquetUnits(files(table), req);
      Map<String, Object> r = LayoutChecks.report("iceberg", req, d, model, files);
      assertEquals(tasks, files.size(), r.toString());
      assertEquals(0, r.get("unsortedFiles"), r.toString());
      assertNull(r.get("overlap"), r.toString());
      assertRecorded(table, d);
      if (tasks == 1) {
        assertBound(req, d, files);
      }
    }
  }
}
