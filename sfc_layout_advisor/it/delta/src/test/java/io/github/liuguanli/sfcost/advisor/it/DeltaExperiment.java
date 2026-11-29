package io.github.liuguanli.sfcost.advisor.it;

import io.github.liuguanli.sfcost.advisor.AdviceSession;
import io.github.liuguanli.sfcost.advisor.AdvisorRequest;
import io.github.liuguanli.sfcost.advisor.Decision;
import io.github.liuguanli.sfcost.advisor.LayoutAdvisor;
import io.github.liuguanli.sfcost.advisor.capability.Phase;
import io.github.liuguanli.sfcost.advisor.json.Json;
import io.github.liuguanli.sfcost.advisor.log.OperationLog;
import io.github.liuguanli.sfcost.advisor.sketch.LayoutModel;
import io.github.liuguanli.sfcost.advisor.spark.ExperimentSupport;
import io.github.liuguanli.sfcost.advisor.spark.ExperimentSupport.Queries;
import io.github.liuguanli.sfcost.advisor.spark.SparkLayoutAdvisor;
import io.github.liuguanli.sfcost.advisor.spark.SparkTestSupport;
import io.github.liuguanli.sfcost.advisor.writer.UnitLevel;
import io.github.liuguanli.sfcost.advisor.writer.WriterSpec;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * Engine experiment (Section 6.3, {@code tools/eval_engines.py}) for Delta Lake: on the 1M-row NYC
 * and TPC-H samples, OPTIMIZE ZORDER BY and liquid clustering, with and without sorting each file
 * by the curve key, are applied as emitted with 100-row row groups at T = 1 and 4; the advisor's
 * pick comes from the calibration queries. Runs only with {@code -Dadvisor.experiment.dir}.
 */
@EnabledIfSystemProperty(named = ExperimentSupport.DIR, matches = ".+")
class DeltaExperiment {
  private static final String ENGINE = "delta";
  private static final String[] METHODS = {
    "delta.optimize.zorder",
    "delta.liquid.hilbert",
    "delta.optimize.zorder.sorted",
    "delta.liquid.hilbert.sorted"
  };
  @TempDir static Path tables;
  private static SparkSession spark;

  @BeforeAll
  static void start() {
    String rgTarget = Long.toString(ExperimentSupport.rgBytes());
    Map<String, String> conf = new LinkedHashMap<>();
    conf.put("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension");
    conf.put(
        "spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog");
    conf.put("spark.hadoop.parquet.block.size", rgTarget);
    spark = SparkTestSupport.start("delta-experiment", false, conf);
    spark.conf().set("parquet.block.size", rgTarget);
    spark.sql("CREATE DATABASE IF NOT EXISTS db");
  }

  @AfterAll
  static void stop() {
    SparkTestSupport.stop(spark);
  }

  /** The as-is table: the input written as one data file per input task. */
  private static String createAsIs(String name, Dataset<Row> input) {
    String path = ExperimentSupport.tableRoot(tables, ENGINE).resolve(name).toUri().toString();
    input.write().format("delta").mode("overwrite").save(path);
    spark.sql("DROP TABLE IF EXISTS db." + name);
    spark.sql("CREATE TABLE db." + name + " USING delta LOCATION '" + path + "'");
    return path;
  }

  private static void drop(String name, String path) {
    spark.sql("DROP TABLE IF EXISTS db." + name);
    ExperimentSupport.delete(path);
  }

  private static List<String> files(String path) {
    List<String> out =
        new ArrayList<>(Arrays.asList(spark.read().format("delta").load(path).inputFiles()));
    Collections.sort(out);
    return out;
  }

  private static AdvisorRequest.Builder request(
      String table,
      Dataset<Row> data,
      long totalRows,
      Queries queries,
      int tasks,
      List<String> before) {
    long beforeBytes = SparkTestSupport.bytes(before);
    int rowsPerRg = ExperimentSupport.estimateRowsPerRg(before, totalRows, beforeBytes);
    boolean exact = ExperimentSupport.rgBytes() <= 1L && tasks == 1;
    int sketchSample = (int) Math.min(totalRows, 1_000_000L);
    int perPartSample = Math.max(100, (int) Math.min(200_000L, (totalRows + 999L) / 1000L));
    return ExperimentSupport.request(ENGINE, data.schema(), queries)
        .table(table)
        .delta(1000, perPartSample)
        .sketch(sketchSample, 16_384, 42)
        .writer(new WriterSpec(tasks, 0, rowsPerRg, UnitLevel.ROW_GROUP, exact))
        .tableBytes(beforeBytes);
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("io.github.liuguanli.sfcost.advisor.spark.ExperimentSupport#datasets")
  void layouts(String dataset) {
    Dataset<Row> input = ExperimentSupport.input(spark, dataset);
    long totalRows = input.count();
    Queries queries = ExperimentSupport.queries(dataset, input.schema());
    select(dataset, input, totalRows, queries);
    for (int tasks : ExperimentSupport.configuredTasks()) {
      for (String method : METHODS) {
        if (!SparkTestSupport.supported(ENGINE, method)) {
          System.out.println("experiment skip " + method + " (not offered by this Delta)");
          continue;
        }
        optimize(dataset, input, totalRows, queries, method, tasks);
      }
    }
  }

  /** Measures the as-is table and records the advisor's OPTIMIZE pick at each T. */
  private static void select(String dataset, Dataset<Row> input, long totalRows, Queries queries) {
    String name = dataset + "_as_is";
    String path = createAsIs(name, input);
    List<String> before = files(path);
    Dataset<Row> current = spark.table("db." + name);
    boolean recordedAsIs = false;
    for (int tasks : ExperimentSupport.configuredTasks()) {
      AdvisorRequest req =
          request("db." + name, current, totalRows, queries, tasks, before)
              .phase(Phase.MAINTENANCE)
              .build();
      OperationLog log = OperationLog.inMemory();
      long t0 = System.nanoTime();
      Decision d = SparkLayoutAdvisor.adviseTable(current, req, log);
      long ms = ExperimentSupport.millisSince(t0);
      ExperimentSupport.write(
          ENGINE, ExperimentSupport.selection(ENGINE, dataset, req, d, ms, log.lines()));
      if (!recordedAsIs) {
        recordedAsIs = true;
        Map<String, Object> asIsExtra = ExperimentSupport.adviseExtra(ms, log.lines());
        asIsExtra.putAll(
            ExperimentSupport.timeNativeSparkQueries(
                spark.read().format("delta").load(path), dataset));
        ExperimentSupport.write(
            ENGINE,
            ExperimentSupport.measured(
                ENGINE,
                dataset,
                req,
                d.asIs,
                null,
                SparkTestSupport.parquetUnits(before, req),
                asIsExtra));
      }
    }
    drop(name, path);
  }

  private static void optimize(
      String dataset,
      Dataset<Row> input,
      long totalRows,
      Queries queries,
      String method,
      int tasks) {
    String name = dataset + "_" + method.substring("delta.".length()).replace('.', '_') + "_" + tasks;
    String path = createAsIs(name, input);
    List<String> before = files(path);
    Dataset<Row> current = spark.table("db." + name);
    AdvisorRequest req =
        request("db." + name, current, totalRows, queries, tasks, before)
            .allow(method)
            .minImprovement(ExperimentSupport.FORCE)
            .build();
    OperationLog log = OperationLog.inMemory();
    try (AdviceSession session = LayoutAdvisor.open(req, log)) {
      long t0 = System.nanoTime();
      Decision d = SparkLayoutAdvisor.adviseTable(current, session);
      long adviseMs = ExperimentSupport.millisSince(t0);
      if (!method.equals(d.chosen.methodId)) {
        throw new AssertionError(method + " not chosen: " + d.reason + " " + Json.write(d.ranked));
      }
      LayoutModel model = session.modelOf(d.chosen);
      ExperimentSupport.adaptive(spark, true);
      long t1 = System.nanoTime();
      try (SparkLayoutAdvisor.Applied applied = SparkLayoutAdvisor.apply(spark, session, d)) {
        // Statements only: OPTIMIZE rewrites the table.
      } finally {
        ExperimentSupport.adaptive(spark, false);
      }
      long applyMs = ExperimentSupport.millisSince(t1);
      Map<?, ?> applied = SparkTestSupport.lastEvent(log.lines(), "apply");
      if (applied == null || !Boolean.TRUE.equals(applied.get("success"))) {
        throw new AssertionError("apply failed: " + applied);
      }
      Map<String, Object> extra = new LinkedHashMap<>();
      extra.put("adviseMs", adviseMs);
      extra.put("applyMs", applyMs);
      extra.put("advisePhasesMs", ExperimentSupport.phases(log.lines()));
      extra.put("decisionId", d.decisionId);
      extra.putAll(
          ExperimentSupport.timeNativeSparkQueries(
              spark.read().format("delta").load(path), dataset));
      ExperimentSupport.write(
          ENGINE,
          ExperimentSupport.measured(
              ENGINE,
              dataset,
              req,
              d.chosen,
              model,
              SparkTestSupport.parquetUnits(files(path), req),
              extra));
    }
    drop(name, path);
  }
}
