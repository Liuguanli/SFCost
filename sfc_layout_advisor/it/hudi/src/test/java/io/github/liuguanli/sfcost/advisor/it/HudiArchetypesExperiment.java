package io.github.liuguanli.sfcost.advisor.it;

import io.github.liuguanli.sfcost.advisor.json.Json;
import io.github.liuguanli.sfcost.advisor.spark.ExperimentSupport;
import io.github.liuguanli.sfcost.advisor.spark.SparkTestSupport;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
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
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.condition.EnabledIfSystemProperty;
import org.junit.jupiter.api.io.TempDir;

/**
 * Reviewer Module 3 native Apache Hudi benchmark: evaluates Q1-Q6 query archetypes (1D narrow
 * strip, 2D isotropic square, dyadic prefix tile, diagonal band, multi-hotspot OR disjunction, and
 * string-prefix + spatial filter) across Hudi {@code bulk_insert} and {@code clustering}
 * ({@code linear}, {@code zorder}, {@code hilbert}) with {@code column_stats} enabled on native
 * {@code spark.read().format("hudi")}.
 */
@EnabledIfSystemProperty(named = "advisor.hudi.archetypes.spec", matches = ".+")
class HudiArchetypesExperiment {
  @TempDir static Path tempRoot;
  private static SparkSession spark;

  @BeforeAll
  static void start() {
    Map<String, String> conf = new LinkedHashMap<>();
    conf.put("spark.serializer", "org.apache.spark.serializer.KryoSerializer");
    conf.put("spark.kryo.registrator", "org.apache.spark.HoodieSparkKryoRegistrar");
    conf.put("spark.sql.extensions", "org.apache.spark.sql.hudi.HoodieSparkSessionExtension");
    conf.put(
        "spark.sql.catalog.spark_catalog", "org.apache.spark.sql.hudi.catalog.HoodieCatalog");
    spark = SparkTestSupport.start("hudi-archetypes", false, conf);
    spark.sql("CREATE DATABASE IF NOT EXISTS hudi_arch");
  }

  @AfterAll
  static void stop() {
    SparkTestSupport.stop(spark);
  }

  private static Map<String, String> baseOptions(String tableName, long rgBytes, int tasks) {
    Map<String, String> o = new LinkedHashMap<>();
    o.put("hoodie.table.name", tableName);
    o.put("hoodie.datasource.write.recordkey.field", "id");
    o.put("hoodie.datasource.write.partitionpath.field", "");
    o.put(
        "hoodie.datasource.write.keygenerator.class",
        "org.apache.hudi.keygen.NonpartitionedKeyGenerator");
    o.put("hoodie.datasource.write.table.type", "COPY_ON_WRITE");
    o.put("hoodie.metadata.enable", "true");
    o.put("hoodie.metadata.index.column.stats.enable", "true");
    o.put("hoodie.parquet.block.size", Long.toString(rgBytes));
    o.put("hoodie.parquet.max.file.size", Long.toString(1L << 34));
    o.put("hoodie.parquet.small.file.limit", "0");
    o.put("hoodie.bulkinsert.shuffle.parallelism", Integer.toString(tasks));
    return o;
  }

  @Test
  @SuppressWarnings("unchecked")
  void runArchetypes() throws IOException {
    Path specPath = Paths.get(System.getProperty("advisor.hudi.archetypes.spec")).toAbsolutePath();
    Map<?, ?> spec = (Map<?, ?>) Json.parse(new String(Files.readAllBytes(specPath), StandardCharsets.UTF_8));
    String inputParquet = (String) spec.get("inputParquet");
    String outJson = (String) spec.get("outputJson");
    String sortCols = (String) spec.get("sortColumns");
    String aggCol = (String) spec.get("aggCol");
    long rgBytes = ((Number) spec.get("rgBytes")).longValue();
    int tasks = ((Number) spec.get("tasks")).intValue();
    List<Map<?, ?>> archetypes = (List<Map<?, ?>>) spec.get("archetypes");

    Path workRoot = ExperimentSupport.tableRoot(tempRoot, "hudi_arch");
    Dataset<Row> input = spark.read().parquet(inputParquet).repartition(tasks);
    input.cache();
    long totalRows = input.count();

    String[][] layouts = {
      {"as_is", "bulk_insert", "NONE"},
      {"bulk_insert.linear", "bulk_insert", "GLOBAL_SORT"},
      {"bulk_insert.zorder", "bulk_insert", "ZORDER"},
      {"bulk_insert.hilbert", "bulk_insert", "HILBERT"},
      {"clustering.linear", "clustering", "linear"},
      {"clustering.zorder", "clustering", "z-order"},
      {"clustering.hilbert", "clustering", "hilbert"}
    };

    List<Object> layoutReports = new ArrayList<>();
    for (String[] lay : layouts) {
      String layoutId = lay[0];
      String mode = lay[1];
      String strategy = lay[2];
      String tblName = "t_" + layoutId.replace('.', '_');
      String tblUri = workRoot.resolve(tblName).toUri().toString();
      spark.sql("DROP TABLE IF EXISTS hudi_arch." + tblName);

      long tWrite0 = System.nanoTime();
      if ("bulk_insert".equals(mode)) {
        Map<String, String> opts = baseOptions(tblName, rgBytes, tasks);
        opts.put("hoodie.datasource.write.operation", "bulk_insert");
        opts.put("hoodie.datasource.write.row.writer.enable", "true");
        if ("NONE".equals(strategy)) {
          opts.put("hoodie.bulkinsert.sort.mode", "NONE");
        } else if ("GLOBAL_SORT".equals(strategy)) {
          spark.conf().set("spark.sql.shuffle.partitions", Integer.toString(tasks));
          opts.put(
              "hoodie.bulkinsert.user.defined.partitioner.class",
              "org.apache.hudi.execution.bulkinsert.RowCustomColumnsSortPartitioner");
          opts.put("hoodie.bulkinsert.user.defined.partitioner.sort.columns", sortCols);
        } else {
          opts.put(
              "hoodie.bulkinsert.user.defined.partitioner.class",
              "org.apache.hudi.execution.bulkinsert.RowSpatialCurveSortPartitioner");
          opts.put("hoodie.clustering.plan.strategy.sort.columns", sortCols);
          opts.put(
              "hoodie.layout.optimize.strategy", "ZORDER".equals(strategy) ? "z-order" : "hilbert");
          opts.put("hoodie.layout.optimize.curve.build.method", "direct");
        }
        input.write().format("hudi").options(opts).mode(SaveMode.Overwrite).save(tblUri);
      } else {
        Map<String, String> initOpts = baseOptions(tblName, rgBytes, tasks);
        initOpts.put("hoodie.datasource.write.operation", "bulk_insert");
        initOpts.put("hoodie.bulkinsert.sort.mode", "NONE");
        input.write().format("hudi").options(initOpts).mode(SaveMode.Overwrite).save(tblUri);

        List<String> initFiles =
            new ArrayList<>(Arrays.asList(spark.read().format("hudi").load(tblUri).inputFiles()));
        long initBytes = Math.max(1024L, SparkTestSupport.bytes(initFiles));
        long targetBytes = Math.max(1024L, (initBytes + tasks - 1) / tasks);
        long allBytes = initBytes + 1024L;
        String clOptsStr =
            "hoodie.clustering.plan.strategy.target.file.max.bytes="
                + targetBytes
                + ",hoodie.clustering.plan.strategy.small.file.limit="
                + allBytes
                + ",hoodie.clustering.plan.strategy.max.bytes.per.group="
                + allBytes
                + ",hoodie.clustering.plan.strategy.max.num.groups=1";

        spark.sql("CREATE TABLE hudi_arch." + tblName + " USING hudi LOCATION '" + tblUri + "'");
        spark.conf().set("spark.sql.shuffle.partitions", Integer.toString(tasks));
        spark.conf().set("hoodie.parquet.block.size", Long.toString(rgBytes));
        spark.conf().set("hoodie.parquet.small.file.limit", "0");
        spark.conf().set("hoodie.metadata.enable", "true");
        spark.conf().set("hoodie.metadata.index.column.stats.enable", "true");
        spark.sql(
            "CALL run_clustering(table => 'hudi_arch."
                + tblName
                + "', order => '"
                + sortCols
                + "', order_strategy => '"
                + strategy
                + "', options => '"
                + clOptsStr
                + "')");
      }
      long writeMs = ExperimentSupport.millisSince(tWrite0);

      Dataset<Row> reader =
          spark
              .read()
              .option("hoodie.metadata.enable", "true")
              .option("hoodie.enable.data.skipping", "true")
              .format("hudi")
              .load(tblUri);
      List<String> dataFiles = new ArrayList<>(Arrays.asList(reader.inputFiles()));
      Collections.sort(dataFiles);
      long tableBytes = SparkTestSupport.bytes(dataFiles);

      // Warm up reader metadata cache on one filter
      reader.filter("id < 0").count();

      Map<String, Object> archTimings = new LinkedHashMap<>();
      for (Map<?, ?> arch : archetypes) {
        String archId = (String) arch.get("id");
        List<String> sqlPreds = (List<String>) arch.get("whereClauses");
        List<Double> qMs = new ArrayList<>();
        for (String whereSql : sqlPreds) {
          long tq = System.nanoTime();
          reader
              .filter(whereSql)
              .agg(
                  org.apache.spark.sql.functions.count("*"),
                  org.apache.spark.sql.functions.sum(aggCol))
              .collect();
          qMs.add(Math.round(((System.nanoTime() - tq) / 1_000_000.0) * 100.0) / 100.0);
        }
        double sum = 0.0;
        for (double v : qMs) {
          sum += v;
        }
        Map<String, Object> aRep = new LinkedHashMap<>();
        aRep.put("queriesTimed", qMs.size());
        aRep.put("meanSparkHudiMs", qMs.isEmpty() ? 0.0 : Math.round((sum / qMs.size()) * 100.0) / 100.0);
        aRep.put("totalSparkHudiSec", Math.round((sum / 1000.0) * 1000.0) / 1000.0);
        archTimings.put(archId, aRep);
      }

      Map<String, Object> lRep = new LinkedHashMap<>();
      lRep.put("layout", layoutId);
      lRep.put("rows", totalRows);
      lRep.put("files", dataFiles.size());
      lRep.put("tableBytes", tableBytes);
      lRep.put("writeOrClusterMs", writeMs);
      lRep.put("archetypes", archTimings);
      layoutReports.add(lRep);

      spark.sql("DROP TABLE IF EXISTS hudi_arch." + tblName);
      ExperimentSupport.delete(tblUri);
    }

    input.unpersist();
    Map<String, Object> root = new LinkedHashMap<>();
    root.put("rows", totalRows);
    root.put("rgBytes", rgBytes);
    root.put("tasks", tasks);
    root.put("sortColumns", sortCols);
    root.put("layouts", layoutReports);
    Path outP = Paths.get(outJson).toAbsolutePath();
    try {
      Files.createDirectories(outP.getParent());
      Files.write(outP, (Json.write(root) + "\n").getBytes(StandardCharsets.UTF_8));
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
  }
}
