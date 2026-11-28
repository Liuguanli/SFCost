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
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.catalyst.analysis.NoSuchTableException;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * Engine experiment (Section 6.3, {@code tools/eval_engines.py}) for Iceberg: on the 1M-row NYC and
 * TPC-H samples, ordered writes and {@code rewrite_data_files} with each sort order are applied as
 * emitted with 100-row row groups at T = 1 and 4; the advisor's rewrite pick comes from the
 * calibration queries. Runs only with {@code -Dadvisor.experiment.dir}.
 */
@EnabledIfSystemProperty(named = ExperimentSupport.DIR, matches = ".+")
class IcebergExperiment {
  private static final String ENGINE = "iceberg";
  private static final String[] REWRITES = {
    "iceberg.rewrite.sort.linear", "iceberg.rewrite.zorder", "iceberg.rewrite.hilbert"
  };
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
    spark = SparkTestSupport.start("iceberg-experiment", false, conf);
  }

  @AfterAll
  static void stop() {
    SparkTestSupport.stop(spark);
  }

  /** Empty unpartitioned table whose Parquet row groups hold 100 rows. */
  private static String create(String name, Dataset<Row> input) {
    String table = "local.db." + name;
    spark.sql("DROP TABLE IF EXISTS " + table + " PURGE");
    spark.sql(
        "CREATE TABLE "
            + table
            + " ("
            + input.schema().toDDL()
            + ") USING iceberg TBLPROPERTIES ('write.parquet.row-group-size-bytes'='1')");
    return table;
  }

  /** The as-is table: the input appended without a sort order, one data file per input task. */
  private static String createAsIs(String name, Dataset<Row> input) {
    String table = create(name, input);
    append(input, table, Collections.emptyMap());
    return table;
  }

  private static void append(Dataset<Row> data, String table, Map<String, String> options) {
    try {
      data.writeTo(table).options(options).append();
    } catch (NoSuchTableException e) {
      throw new IllegalStateException(e);
    }
  }

  private static void drop(String table) {
    spark.sql("DROP TABLE IF EXISTS " + table + " PURGE");
  }

  /**
   * The scan that adviseTable reads. Iceberg plans a split per row group and charges each a 4 MB
   * open cost, which here makes 2,500 tasks; Iceberg's own rewrite reads with no open cost.
   */
  private static Dataset<Row> scan(String table) {
    return spark.read().option("file-open-cost", "0").table(table);
  }

  private static List<String> files(String table) {
    List<String> out = new ArrayList<>();
    for (Row r : spark.sql("SELECT file_path FROM " + table + ".files").collectAsList()) {
      out.add(r.getString(0));
    }
    Collections.sort(out);
    return out;
  }

  private static AdvisorRequest.Builder request(String table, Dataset<Row> data, Queries q, int t) {
    return ExperimentSupport.request(ENGINE, data.schema(), q)
        .table(table)
        .catalog("local")
        .writer(
            new WriterSpec(t, 0, ExperimentSupport.ROW_GROUP_ROWS, UnitLevel.ROW_GROUP, true));
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("io.github.liuguanli.sfcost.advisor.spark.ExperimentSupport#datasets")
  void layouts(String dataset) {
    Dataset<Row> input = ExperimentSupport.input(spark, dataset);
    Queries queries = ExperimentSupport.queries(dataset, input.schema());
    select(dataset, input, queries);
    for (int tasks : ExperimentSupport.TASKS) {
      write(dataset, input, queries, "iceberg.write.ordered.linear", tasks);
    }
    // Each input task sorts its own rows: T is the number of input tasks.
    write(dataset, input, queries, "iceberg.write.locally_ordered.linear", 4);
    for (int tasks : ExperimentSupport.TASKS) {
      for (String method : REWRITES) {
        if (!SparkTestSupport.supported(ENGINE, method)) {
          System.out.println("experiment skip " + method + " (not offered by this Iceberg)");
          continue;
        }
        rewrite(dataset, input, queries, method, tasks);
      }
    }
  }

  /** Measures the as-is table and records the advisor's rewrite pick at each T. */
  private static void select(String dataset, Dataset<Row> input, Queries queries) {
    String table = createAsIs(dataset + "_as_is", input);
    List<String> before = files(table);
    Dataset<Row> current = scan(table);
    for (int tasks : ExperimentSupport.TASKS) {
      AdvisorRequest req =
          request(table, current, queries, tasks)
              .tableBytes(SparkTestSupport.bytes(before))
              .phase(Phase.MAINTENANCE)
              .build();
      OperationLog log = OperationLog.inMemory();
      long t0 = System.nanoTime();
      Decision d = SparkLayoutAdvisor.adviseTable(current, req, log);
      long ms = ExperimentSupport.millisSince(t0);
      ExperimentSupport.write(
          ENGINE, ExperimentSupport.selection(ENGINE, dataset, req, d, ms, log.lines()));
      if (tasks == 1) {
        ExperimentSupport.write(
            ENGINE,
            ExperimentSupport.measured(
                ENGINE,
                dataset,
                req,
                d.asIs,
                null,
                SparkTestSupport.parquetUnits(before, req),
                ExperimentSupport.adviseExtra(ms, log.lines())));
      }
    }
    drop(table);
  }

  private static String name(String dataset, String method, int tasks) {
    return dataset + "_" + method.substring("iceberg.".length()).replace('.', '_') + "_" + tasks;
  }

  private static void write(
      String dataset, Dataset<Row> input, Queries queries, String method, int tasks) {
    String table = create(name(dataset, method, tasks), input);
    AdvisorRequest req =
        request(table, input, queries, tasks)
            .allow(method)
            .minImprovement(ExperimentSupport.FORCE)
            .build();
    OperationLog log = OperationLog.inMemory();
    try (AdviceSession session = LayoutAdvisor.open(req, log)) {
      long t0 = System.nanoTime();
      Decision d = SparkLayoutAdvisor.advise(input, session);
      long adviseMs = ExperimentSupport.millisSince(t0);
      LayoutModel model = chosen(session, d, method);
      ExperimentSupport.adaptive(spark, true);
      long t1 = System.nanoTime();
      try (SparkLayoutAdvisor.Applied applied = SparkLayoutAdvisor.apply(spark, session, d)) {
        append(input, table, applied.writeOptions());
      } finally {
        ExperimentSupport.adaptive(spark, false);
      }
      record(dataset, req, d, model, log, files(table), adviseMs, ExperimentSupport.millisSince(t1));
    }
    drop(table);
  }

  private static void rewrite(
      String dataset, Dataset<Row> input, Queries queries, String method, int tasks) {
    String table = createAsIs(name(dataset, method, tasks), input);
    List<String> before = files(table);
    Dataset<Row> current = scan(table);
    AdvisorRequest req =
        request(table, current, queries, tasks)
            .tableBytes(SparkTestSupport.bytes(before))
            .allow(method)
            .minImprovement(ExperimentSupport.FORCE)
            .build();
    OperationLog log = OperationLog.inMemory();
    try (AdviceSession session = LayoutAdvisor.open(req, log)) {
      long t0 = System.nanoTime();
      Decision d = SparkLayoutAdvisor.adviseTable(current, session);
      long adviseMs = ExperimentSupport.millisSince(t0);
      LayoutModel model = chosen(session, d, method);
      ExperimentSupport.adaptive(spark, true);
      long t1 = System.nanoTime();
      try (SparkLayoutAdvisor.Applied applied = SparkLayoutAdvisor.apply(spark, session, d)) {
        // Statements only: rewrite_data_files rewrites the table.
      } finally {
        ExperimentSupport.adaptive(spark, false);
      }
      record(dataset, req, d, model, log, files(table), adviseMs, ExperimentSupport.millisSince(t1));
    }
    drop(table);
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
