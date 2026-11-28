package io.github.liuguanli.sfcost.advisor.it;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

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
import org.apache.spark.sql.SaveMode;
import org.apache.spark.sql.SparkSession;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;

/**
 * Apache Hudi 1.2.1 on Spark 4.1 (Spark 3.5 with profile spark35): bulk_insert with a sort
 * partitioner and clustering with {@code run_clustering} are applied as emitted, and the base
 * files Hudi writes are checked against the advisor's model of Hudi's keys and its score.
 */
class HudiLayoutTest {
  @TempDir static Path tables;
  private static SparkSession spark;

  @BeforeAll
  static void start() {
    Map<String, String> conf = new LinkedHashMap<>();
    conf.put("spark.serializer", "org.apache.spark.serializer.KryoSerializer");
    conf.put("spark.kryo.registrator", "org.apache.spark.HoodieSparkKryoRegistrar");
    conf.put("spark.sql.extensions", "org.apache.spark.sql.hudi.HoodieSparkSessionExtension");
    conf.put(
        "spark.sql.catalog.spark_catalog", "org.apache.spark.sql.hudi.catalog.HoodieCatalog");
    spark = SparkTestSupport.start("hudi-it", false, conf);
    spark.sql("CREATE DATABASE IF NOT EXISTS db");
  }

  @AfterAll
  static void stop() {
    SparkTestSupport.stop(spark);
  }

  /** 3000 rows in 4 input partitions, in id order (random in u and v). */
  private static Dataset<Row> data() {
    return SparkTestSupport.withColumns(spark.range(0, 3000, 1, 4));
  }

  /** Write options of an unpartitioned copy-on-write table whose row groups hold 100 rows. */
  private static Map<String, String> options(String name) {
    Map<String, String> o = new LinkedHashMap<>();
    o.put("hoodie.table.name", name);
    o.put("hoodie.datasource.write.recordkey.field", "id");
    o.put("hoodie.datasource.write.partitionpath.field", "");
    o.put(
        "hoodie.datasource.write.keygenerator.class",
        "org.apache.hudi.keygen.NonpartitionedKeyGenerator");
    o.put("hoodie.datasource.write.table.type", "COPY_ON_WRITE");
    o.put("hoodie.metadata.enable", "false");
    o.put("hoodie.parquet.block.size", "1");
    return o;
  }

  private static String path(String name) {
    return tables.resolve(name).toUri().toString();
  }

  private static String register(String name, String path) {
    spark.sql("DROP TABLE IF EXISTS db." + name);
    spark.sql("CREATE TABLE db." + name + " USING hudi LOCATION '" + path + "'");
    return "db." + name;
  }

  /** Base files of the latest snapshot. */
  private static List<String> files(String path) {
    List<String> out =
        new ArrayList<>(Arrays.asList(spark.read().format("hudi").load(path).inputFiles()));
    Collections.sort(out);
    return out;
  }

  /** Extra metadata of the table's latest completed commit. */
  private static Map<String, String> commitMetadata(String table) {
    Map<String, String> out = new HashMap<>();
    for (Row r :
        spark
            .sql("CALL show_commit_extra_metadata(table => '" + table + "')")
            .collectAsList()) {
      out.put(r.getString(2), r.getString(3));
    }
    return out;
  }

  private static void assertApplied(OperationLog log) {
    Map<?, ?> applied = SparkTestSupport.lastEvent(log.lines(), "apply");
    assertNotNull(applied, "apply event");
    assertEquals(Boolean.TRUE, applied.get("success"), applied.toString());
  }

  private static void assertLayout(
      AdvisorRequest req, Decision d, LayoutModel model, List<ParquetUnits> files, int tasks) {
    Map<String, Object> r = LayoutChecks.report("hudi", req, d, model, files);
    assertEquals(tasks, files.size(), r.toString());
    assertEquals(0, r.get("unsortedFiles"), r.toString());
    assertNull(r.get("overlap"), r.toString());
    if (tasks == 1) {
      assertEquals(Guarantee.UPPER_BOUND, d.chosen.guarantee, d.chosen.notes.toString());
      assertEquals(Collections.emptyList(), LayoutChecks.violations(req, d, files));
    }
  }

  @ParameterizedTest(name = "{0} T={1}")
  @CsvSource({
    "hudi.bulk_insert.linear, 1",
    "hudi.bulk_insert.linear, 4",
    "hudi.bulk_insert.zorder, 1",
    "hudi.bulk_insert.zorder, 4",
    "hudi.bulk_insert.hilbert, 1",
    "hudi.bulk_insert.hilbert, 4"
  })
  void bulkInsertWritesOneSortedRangePerTask(String method, int tasks) {
    String name = method.substring("hudi.".length()).replace('.', '_') + "_" + tasks;
    String path = path(name);
    Dataset<Row> data = data();
    AdvisorRequest req =
        SparkTestSupport.request("hudi", data.schema())
            .table("db." + name)
            .writer(new WriterSpec(tasks, 0, 100, UnitLevel.ROW_GROUP, true))
            .allow(method)
            .minImprovement(0)
            .build();
    OperationLog log = OperationLog.inMemory();
    try (AdviceSession session = LayoutAdvisor.open(req, log)) {
      Decision d = SparkLayoutAdvisor.advise(data, session);
      assertEquals(method, d.chosen.methodId, d.reason + " " + Json.write(d.ranked));
      LayoutModel model = session.modelOf(d.chosen);
      // AQE is on by default in Spark; the emitted settings must still give T sorted ranges.
      spark.conf().set("spark.sql.adaptive.enabled", "true");
      try (SparkLayoutAdvisor.Applied applied = SparkLayoutAdvisor.apply(spark, session, d)) {
        data.write()
            .format("hudi")
            .options(options(name))
            .options(applied.writeOptions())
            .mode(SaveMode.Overwrite)
            .save(path);
      } finally {
        spark.conf().set("spark.sql.adaptive.enabled", "false");
      }
      assertApplied(log);
      assertLayout(req, d, model, SparkTestSupport.parquetUnits(files(path), req), tasks);
      Map<String, String> meta = commitMetadata(register(name, path));
      assertEquals(d.decisionId, meta.get("sfc.layout.decision-id"), meta.toString());
      assertEquals(method, meta.get("sfc.layout.method"), meta.toString());
    }
  }

  @ParameterizedTest(name = "{0} T={1}")
  @CsvSource({
    "hudi.clustering.linear, 1",
    "hudi.clustering.linear, 4",
    "hudi.clustering.zorder, 1",
    "hudi.clustering.zorder, 4",
    "hudi.clustering.hilbert, 1",
    "hudi.clustering.hilbert, 4"
  })
  void clusteringRewritesTheTable(String method, int tasks) {
    String name = method.substring("hudi.".length()).replace('.', '_') + "_" + tasks;
    String path = path(name);
    Map<String, String> initial = options(name);
    initial.put("hoodie.datasource.write.operation", "bulk_insert");
    initial.put("hoodie.bulkinsert.sort.mode", "NONE");
    initial.put("hoodie.bulkinsert.shuffle.parallelism", "4");
    data().write().format("hudi").options(initial).mode(SaveMode.Overwrite).save(path);
    List<String> before = files(path);
    assertEquals(4, before.size());
    String table = register(name, path);
    Dataset<Row> current = spark.table(table);
    AdvisorRequest req =
        SparkTestSupport.request("hudi", current.schema())
            .table(table)
            // One output file holds every row, so its row groups are exact; T > 1 file boundaries
            // come from Hudi's size-based plan and Spark's sampled range partitioning.
            .writer(new WriterSpec(tasks, 0, 100, UnitLevel.ROW_GROUP, tasks == 1))
            .tableBytes(SparkTestSupport.bytes(before))
            .allow(method)
            .minImprovement(0)
            .build();
    OperationLog log = OperationLog.inMemory();
    try (AdviceSession session = LayoutAdvisor.open(req, log)) {
      // The as-is layout is the 4 base files, cut into their 100-row row groups.
      Decision d = SparkLayoutAdvisor.adviseTable(current, session);
      List<ParquetUnits> old = SparkTestSupport.parquetUnits(before, req);
      assertEquals(LayoutChecks.units(old, UnitLevel.ROW_GROUP), d.asIs.units, Json.write(d.asIs));
      assertArrayEquals(LayoutChecks.kept(req.workload, old, UnitLevel.ROW_GROUP), d.asIs.v);
      assertEquals(method, d.chosen.methodId, d.reason + " " + Json.write(d.ranked));
      LayoutModel model = session.modelOf(d.chosen);
      // Clustering writes with the table config and session hoodie.* settings; the options of
      // the earlier write do not carry over, so the 100-row row groups are set again here.
      spark.conf().set("hoodie.parquet.block.size", "1");
      try (SparkLayoutAdvisor.Applied applied = SparkLayoutAdvisor.apply(spark, session, d)) {
        assertTrue(applied.writeOptions().isEmpty());
      } finally {
        spark.conf().unset("hoodie.parquet.block.size");
      }
      assertApplied(log);
      assertLayout(req, d, model, SparkTestSupport.parquetUnits(files(path), req), tasks);
    }
  }
}
