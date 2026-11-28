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
import io.github.liuguanli.sfcost.advisor.json.Json;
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
import java.util.Arrays;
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
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * Delta Lake (4.4.1 on Spark 4.1; 3.3.3 with profile spark35): OPTIMIZE ZORDER BY and liquid
 * clustering are applied as emitted, and the data files Delta writes are checked against the
 * advisor's model of Delta's range-id keys and its score.
 */
class DeltaLayoutTest {
  @TempDir static Path tables;
  private static SparkSession spark;

  @BeforeAll
  static void start() {
    Map<String, String> conf = new LinkedHashMap<>();
    conf.put("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension");
    conf.put(
        "spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog");
    spark = SparkTestSupport.start("delta-it", false, conf);
    spark.sql("CREATE DATABASE IF NOT EXISTS db");
  }

  @AfterAll
  static void stop() {
    SparkTestSupport.stop(spark);
  }

  /** 3000 rows written as 4 files in id order (random in u and v); returns the table's path. */
  private static String create(String name) {
    String path = tables.resolve(name).toUri().toString();
    SparkTestSupport.withColumns(spark.range(0, 3000, 1, 4))
        .write()
        .format("delta")
        .mode("overwrite")
        .save(path);
    spark.sql("DROP TABLE IF EXISTS db." + name);
    spark.sql("CREATE TABLE db." + name + " USING delta LOCATION '" + path + "'");
    return path;
  }

  /** Data files of the latest snapshot. */
  private static List<String> files(String path) {
    List<String> out =
        new ArrayList<>(Arrays.asList(spark.read().format("delta").load(path).inputFiles()));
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

  /** The userMetadata of the table's latest OPTIMIZE commit, parsed as JSON. */
  private static Map<?, ?> optimizeMetadata(String table) {
    Row r =
        spark
            .sql("DESCRIBE HISTORY " + table)
            .where("operation = 'OPTIMIZE'")
            .orderBy(org.apache.spark.sql.functions.col("version").desc())
            .select("userMetadata")
            .first();
    assertNotNull(r.getString(0), "OPTIMIZE userMetadata");
    return (Map<?, ?>) Json.parse(r.getString(0));
  }

  @ParameterizedTest(name = "{0} T={1}")
  @CsvSource({
    "delta.optimize.zorder, 1",
    "delta.optimize.zorder, 4",
    "delta.liquid.hilbert, 1",
    "delta.liquid.hilbert, 4"
  })
  void optimizeWritesOneKeyRangePerFile(String method, int tasks) {
    String name = method.substring("delta.".length()).replace('.', '_') + "_" + tasks;
    String table = "db." + name;
    String path = create(name);
    List<String> before = files(path);
    assertEquals(4, before.size());
    Dataset<Row> current = spark.table(table);
    AdvisorRequest req =
        SparkTestSupport.request("delta", current.schema())
            .table(table)
            // One file holds every row, so its row count is exact; T > 1 file boundaries come from
            // Spark's sampled range partitioning on (key, random byte).
            .writer(new WriterSpec(tasks, 0, 100, UnitLevel.FILE, tasks == 1))
            .tableBytes(SparkTestSupport.bytes(before))
            .allow(method)
            .minImprovement(0)
            .build();
    OperationLog log = OperationLog.inMemory();
    try (AdviceSession session = LayoutAdvisor.open(req, log)) {
      // The scan packs the 4 small files into fewer tasks; adviseTable still scores the 4 files.
      Decision d = SparkLayoutAdvisor.adviseTable(current, session);
      List<ParquetUnits> old = SparkTestSupport.parquetUnits(before, req);
      assertEquals(4, d.asIs.units, Json.write(d.asIs));
      assertArrayEquals(LayoutChecks.kept(req.workload, old, UnitLevel.FILE), d.asIs.v);
      assertEquals(Guarantee.UPPER_BOUND, d.asIs.guarantee, d.asIs.notes.toString());
      assertEquals(method, d.chosen.methodId, d.reason + " " + Json.write(d.ranked));
      assertTrue(d.chosen.keyOrderExact, "complete range-id sample: " + d.chosen.notes);
      LayoutModel model = session.modelOf(d.chosen);
      // AQE is on by default in Spark; OPTIMIZE's range repartitioning must still give T files.
      spark.conf().set("spark.sql.adaptive.enabled", "true");
      try (SparkLayoutAdvisor.Applied applied = SparkLayoutAdvisor.apply(spark, session, d)) {
        assertTrue(applied.writeOptions().isEmpty());
      } finally {
        spark.conf().set("spark.sql.adaptive.enabled", "false");
      }
      Map<?, ?> appliedEvent = SparkTestSupport.lastEvent(log.lines(), "apply");
      assertEquals(Boolean.TRUE, appliedEvent.get("success"), appliedEvent.toString());

      List<ParquetUnits> files = SparkTestSupport.parquetUnits(files(path), req);
      Map<String, Object> r = LayoutChecks.report("delta", req, d, model, files);
      assertEquals(tasks, files.size(), r.toString());
      // Rows with equal keys may straddle two files (the random byte), so ranges may touch.
      assertNull(r.get("overlap"), r.toString());

      assertEquals(d.decisionId, optimizeMetadata(table).get("sfc.layout.decision-id"));
      Map<String, String> props = properties(table);
      assertEquals(d.decisionId, props.get("sfc.layout.decision-id"), props.toString());
      assertEquals(method, props.get("sfc.layout.method"), props.toString());
      if (method.equals("delta.liquid.hilbert")) {
        Row detail = spark.sql("DESCRIBE DETAIL " + table).select("clusteringColumns").first();
        assertEquals(Arrays.asList("u", "v"), detail.getList(0));
      }
      if (tasks == 1) {
        assertEquals(Guarantee.UPPER_BOUND, d.chosen.guarantee, d.chosen.notes.toString());
        assertEquals(Collections.emptyList(), LayoutChecks.violations(req, d, files));
      }
    }
  }

  /**
   * Delta 4.0+ with sortWithinFiles: each file is a key range sorted by the curve key, so the
   * score is checked at row-group level.
   */
  @ParameterizedTest(name = "{0} T={1}")
  @CsvSource({
    "delta.optimize.zorder.sorted, 1",
    "delta.optimize.zorder.sorted, 4",
    "delta.liquid.hilbert.sorted, 1",
    "delta.liquid.hilbert.sorted, 4"
  })
  void sortedOptimizeWritesSortedKeyRanges(String method, int tasks) {
    assumeTrue(SparkTestSupport.supported("delta", method), method + " needs Delta 4.0+");
    String name = method.substring("delta.".length()).replace('.', '_') + "_" + tasks;
    String table = "db." + name;
    String path = create(name);
    List<String> before = files(path);
    Dataset<Row> current = spark.table(table);
    AdvisorRequest req =
        SparkTestSupport.request("delta", current.schema())
            .table(table)
            // 100-row row groups (parquet.block.size below); T > 1 file boundaries are sampled.
            .writer(new WriterSpec(tasks, 0, 100, UnitLevel.ROW_GROUP, true))
            .tableBytes(SparkTestSupport.bytes(before))
            .allow(method)
            .minImprovement(0)
            .build();
    OperationLog log = OperationLog.inMemory();
    try (AdviceSession session = LayoutAdvisor.open(req, log)) {
      Decision d = SparkLayoutAdvisor.adviseTable(current, session);
      assertEquals(method, d.chosen.methodId, d.reason + " " + Json.write(d.ranked));
      assertTrue(d.chosen.keyOrderExact, "complete range-id sample: " + d.chosen.notes);
      LayoutModel model = session.modelOf(d.chosen);
      // Delta's Parquet writer reads the session conf; a 1-byte target closes a row group at
      // Parquet's first size check, every 100 rows.
      spark.conf().set("parquet.block.size", "1");
      spark.conf().set("spark.sql.adaptive.enabled", "true");
      try (SparkLayoutAdvisor.Applied applied = SparkLayoutAdvisor.apply(spark, session, d)) {
        assertTrue(applied.writeOptions().isEmpty());
      } finally {
        spark.conf().set("spark.sql.adaptive.enabled", "false");
        spark.conf().unset("parquet.block.size");
      }
      Map<?, ?> appliedEvent = SparkTestSupport.lastEvent(log.lines(), "apply");
      assertEquals(Boolean.TRUE, appliedEvent.get("success"), appliedEvent.toString());

      List<ParquetUnits> files = SparkTestSupport.parquetUnits(files(path), req);
      Map<String, Object> r = LayoutChecks.report("delta", req, d, model, files);
      assertEquals(tasks, files.size(), r.toString());
      assertEquals(0, r.get("unsortedFiles"), r.toString());
      assertNull(r.get("overlap"), r.toString());
      assertEquals(d.decisionId, optimizeMetadata(table).get("sfc.layout.decision-id"));
      assertEquals(method, properties(table).get("sfc.layout.method"));
      if (tasks == 1) {
        assertEquals(d.chosen.units, ((Number) r.get("actualUnits")).longValue(), r.toString());
        assertEquals(Guarantee.UPPER_BOUND, d.chosen.guarantee, d.chosen.notes.toString());
        assertEquals(Collections.emptyList(), LayoutChecks.violations(req, d, files));
      }
    }
  }
}
