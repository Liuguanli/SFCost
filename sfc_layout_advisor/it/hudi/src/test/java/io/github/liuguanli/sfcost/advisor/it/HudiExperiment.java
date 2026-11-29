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
import org.apache.spark.sql.SaveMode;
import org.apache.spark.sql.SparkSession;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * Engine experiment (Section 6.3, {@code tools/eval_engines.py}) for Hudi: on the 1M-row NYC and
 * TPC-H samples, every Hudi method is applied as emitted with 100-row row groups at T = 1 and 4,
 * and the advisor's count per query is recorded next to the row groups a min/max reader keeps in
 * the written base files; the advisor's clustering pick comes from the calibration queries. Runs
 * only with {@code -Dadvisor.experiment.dir}.
 */
@EnabledIfSystemProperty(named = ExperimentSupport.DIR, matches = ".+")
class HudiExperiment {
  private static final String ENGINE = "hudi";
  private static final String[] CURVES = {"linear", "zorder", "hilbert"};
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
    spark = SparkTestSupport.start("hudi-experiment", false, conf);
    spark.sql("CREATE DATABASE IF NOT EXISTS db");
  }

  @AfterAll
  static void stop() {
    SparkTestSupport.stop(spark);
  }

  /** Copy-on-write table with configured Parquet row-group byte size; one task writes one file. */
  private static Map<String, String> options(String name) {
    boolean colStats = Boolean.parseBoolean(System.getProperty("advisor.hudi.columnStats", "false"));
    Map<String, String> o = new LinkedHashMap<>();
    o.put("hoodie.table.name", name);
    o.put("hoodie.datasource.write.recordkey.field", "id");
    o.put("hoodie.datasource.write.partitionpath.field", "");
    o.put(
        "hoodie.datasource.write.keygenerator.class",
        "org.apache.hudi.keygen.NonpartitionedKeyGenerator");
    o.put("hoodie.datasource.write.table.type", "COPY_ON_WRITE");
    o.put("hoodie.metadata.enable", Boolean.toString(colStats));
    if (colStats) {
      o.put("hoodie.metadata.index.column.stats.enable", "true");
    }
    o.put("hoodie.parquet.block.size", Long.toString(ExperimentSupport.rgBytes()));
    o.put("hoodie.parquet.max.file.size", Long.toString(1L << 34));
    o.put("hoodie.parquet.small.file.limit", "0");
    return o;
  }

  private static Dataset<Row> nativeRead(String path) {
    boolean colStats = Boolean.parseBoolean(System.getProperty("advisor.hudi.columnStats", "false"));
    return spark
        .read()
        .option("hoodie.metadata.enable", Boolean.toString(colStats))
        .option("hoodie.enable.data.skipping", Boolean.toString(colStats))
        .format("hudi")
        .load(path);
  }

  private static String path(String name) {
    return ExperimentSupport.tableRoot(tables, ENGINE).resolve(name).toUri().toString();
  }

  /** The as-is table: bulk_insert without sorting, one base file per input task. */
  private static String writeAsIs(Dataset<Row> input, String name) {
    String path = path(name);
    Map<String, String> o = options(name);
    o.put("hoodie.datasource.write.operation", "bulk_insert");
    o.put("hoodie.bulkinsert.sort.mode", "NONE");
    o.put("hoodie.bulkinsert.shuffle.parallelism", "4");
    input.write().format("hudi").options(o).mode(SaveMode.Overwrite).save(path);
    spark.sql("DROP TABLE IF EXISTS db." + name);
    spark.sql("CREATE TABLE db." + name + " USING hudi LOCATION '" + path + "'");
    return path;
  }

  private static void drop(String name, String path) {
    spark.sql("DROP TABLE IF EXISTS db." + name);
    ExperimentSupport.delete(path);
  }

  private static List<String> files(String path) {
    List<String> out =
        new ArrayList<>(Arrays.asList(spark.read().format("hudi").load(path).inputFiles()));
    Collections.sort(out);
    return out;
  }

  private static WriterSpec writer(int tasks, boolean rowsExact, int rowsPerRg) {
    boolean exact = rowsExact && ExperimentSupport.rgBytes() <= 1L;
    return new WriterSpec(tasks, 0, rowsPerRg, UnitLevel.ROW_GROUP, exact);
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("io.github.liuguanli.sfcost.advisor.spark.ExperimentSupport#datasets")
  void layouts(String dataset) {
    Dataset<Row> input = ExperimentSupport.input(spark, dataset);
    long totalRows = input.count();
    Queries queries = ExperimentSupport.queries(dataset, input.schema());
    int estRgRows = select(dataset, input, totalRows, queries);
    for (int tasks : ExperimentSupport.configuredTasks()) {
      for (String curve : CURVES) {
        bulkInsert(dataset, input, queries, "hudi.bulk_insert." + curve, tasks, estRgRows);
        cluster(dataset, input, totalRows, queries, "hudi.clustering." + curve, tasks);
      }
    }
  }

  /** Measures the as-is table, records the clustering pick at each T, and returns estimated RG rows. */
  private static int select(String dataset, Dataset<Row> input, long totalRows, Queries queries) {
    String name = dataset + "_as_is";
    String path = writeAsIs(input, name);
    List<String> before = files(path);
    long beforeBytes = SparkTestSupport.bytes(before);
    int rowsPerRg = ExperimentSupport.estimateRowsPerRg(before, totalRows, beforeBytes);
    Dataset<Row> current = spark.table("db." + name);
    int[] taskList = ExperimentSupport.configuredTasks();
    boolean recordedAsIs = false;
    for (int tasks : taskList) {
      AdvisorRequest req =
          ExperimentSupport.request(ENGINE, current.schema(), queries)
              .table("db." + name)
              .writer(writer(tasks, tasks == 1, rowsPerRg))
              .tableBytes(beforeBytes)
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
        asIsExtra.putAll(ExperimentSupport.timeNativeSparkQueries(nativeRead(path), dataset));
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
    return rowsPerRg;
  }

  private static void bulkInsert(
      String dataset,
      Dataset<Row> input,
      Queries queries,
      String method,
      int tasks,
      int rowsPerRg) {
    String name = dataset + "_" + method.substring("hudi.".length()).replace('.', '_') + "_" + tasks;
    String path = path(name);
    AdvisorRequest req =
        ExperimentSupport.request(ENGINE, input.schema(), queries)
            .table("db." + name)
            .writer(writer(tasks, true, rowsPerRg))
            .allow(method)
            .minImprovement(ExperimentSupport.FORCE)
            .build();
    OperationLog log = OperationLog.inMemory();
    try (AdviceSession session = LayoutAdvisor.open(req, log)) {
      long t0 = System.nanoTime();
      Decision d = SparkLayoutAdvisor.advise(input, session);
      long adviseMs = ExperimentSupport.millisSince(t0);
      LayoutModel model = chosen(session, d, method);
      long t1 = System.nanoTime();
      ExperimentSupport.adaptive(spark, true);
      try (SparkLayoutAdvisor.Applied applied = SparkLayoutAdvisor.apply(spark, session, d)) {
        input
            .write()
            .format("hudi")
            .options(options(name))
            .options(applied.writeOptions())
            .mode(SaveMode.Overwrite)
            .save(path);
      } finally {
        ExperimentSupport.adaptive(spark, false);
      }
      record(
          dataset, req, d, model, log, path, files(path), adviseMs, ExperimentSupport.millisSince(t1));
    }
    ExperimentSupport.delete(path);
  }

  private static void cluster(
      String dataset,
      Dataset<Row> input,
      long totalRows,
      Queries queries,
      String method,
      int tasks) {
    String name = dataset + "_" + method.substring("hudi.".length()).replace('.', '_') + "_" + tasks;
    String path = writeAsIs(input, name);
    List<String> before = files(path);
    long beforeBytes = SparkTestSupport.bytes(before);
    int rowsPerRg = ExperimentSupport.estimateRowsPerRg(before, totalRows, beforeBytes);
    Dataset<Row> current = spark.table("db." + name);
    AdvisorRequest req =
        ExperimentSupport.request(ENGINE, current.schema(), queries)
            .table("db." + name)
            .writer(writer(tasks, tasks == 1, rowsPerRg))
            .tableBytes(beforeBytes)
            .allow(method)
            .minImprovement(ExperimentSupport.FORCE)
            .build();
    OperationLog log = OperationLog.inMemory();
    try (AdviceSession session = LayoutAdvisor.open(req, log)) {
      long t0 = System.nanoTime();
      Decision d = SparkLayoutAdvisor.adviseTable(current, session);
      long adviseMs = ExperimentSupport.millisSince(t0);
      LayoutModel model = chosen(session, d, method);
      spark.conf().set("hoodie.parquet.block.size", Long.toString(ExperimentSupport.rgBytes()));
      spark.conf().set("hoodie.parquet.small.file.limit", "0");
      ExperimentSupport.adaptive(spark, true);
      long t1 = System.nanoTime();
      try (SparkLayoutAdvisor.Applied applied = SparkLayoutAdvisor.apply(spark, session, d)) {
        // Statements only: run_clustering rewrites the table.
      } finally {
        ExperimentSupport.adaptive(spark, false);
        spark.conf().unset("hoodie.parquet.block.size");
        spark.conf().unset("hoodie.parquet.small.file.limit");
      }
      record(
          dataset, req, d, model, log, path, files(path), adviseMs, ExperimentSupport.millisSince(t1));
    }
    drop(name, path);
  }

  private static LayoutModel chosen(AdviceSession session, Decision d, String method) {
    if (!method.equals(d.chosen.methodId)) {
      throw new AssertionError(method + " not chosen: " + d.reason + " " + Json.write(d.ranked));
    }
    return session.modelOf(d.chosen);
  }

  private static void record(
      String dataset,
      AdvisorRequest req,
      Decision d,
      LayoutModel model,
      OperationLog log,
      String hudiPath,
      List<String> files,
      long adviseMs,
      long applyMs) {
    Map<?, ?> applied = SparkTestSupport.lastEvent(log.lines(), "apply");
    if (applied == null || !Boolean.TRUE.equals(applied.get("success"))) {
      throw new AssertionError("apply failed: " + applied);
    }
    Map<String, Object> extra = new LinkedHashMap<>();
    extra.put("adviseMs", adviseMs);
    extra.put("applyMs", applyMs);
    extra.put("advisePhasesMs", ExperimentSupport.phases(log.lines()));
    extra.put("decisionId", d.decisionId);
    extra.putAll(ExperimentSupport.timeNativeSparkQueries(nativeRead(hudiPath), dataset));
    ExperimentSupport.write(
        ENGINE,
        ExperimentSupport.measured(
            ENGINE,
            dataset,
            req,
            d.chosen,
            model,
            SparkTestSupport.parquetUnits(files, req),
            extra));
  }
}
