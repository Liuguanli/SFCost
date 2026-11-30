package io.github.liuguanli.sfcost.advisor.spark;

import static org.apache.spark.sql.functions.col;
import static org.apache.spark.sql.functions.spark_partition_id;
import static org.junit.jupiter.api.Assertions.assertEquals;

import io.github.liuguanli.sfcost.advisor.AdvisorRequest;
import io.github.liuguanli.sfcost.advisor.Decision;
import io.github.liuguanli.sfcost.advisor.LayoutAdvisor;
import io.github.liuguanli.sfcost.advisor.capability.CapabilityRegistry;
import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import io.github.liuguanli.sfcost.advisor.data.Rows;
import io.github.liuguanli.sfcost.advisor.json.Json;
import io.github.liuguanli.sfcost.advisor.log.OperationLog;
import io.github.liuguanli.sfcost.advisor.query.Workload;
import io.github.liuguanli.sfcost.advisor.writer.UnitLevel;
import io.github.liuguanli.sfcost.advisor.writer.WriterSpec;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.types.StructType;

/** Local Spark sessions and deterministic test tables. */
public final class SparkTestSupport {
  public static final String SPARK_VERSION = org.apache.spark.package$.MODULE$.SPARK_VERSION();

  private SparkTestSupport() {}

  /**
   * Local session with 3 cores and AQE off. With {@code kryo}, task results and broadcasts use
   * Kryo with registration required, the strictest serializer setting.
   */
  public static SparkSession start(String app, boolean kryo) {
    return start(app, kryo, Collections.emptyMap());
  }

  /** As {@link #start(String, boolean)}, then applies {@code extra} settings (engine extensions). */
  public static SparkSession start(String app, boolean kryo, Map<String, String> extra) {
    String master = System.getProperty("advisor.spark.master", "local[3]");
    String workRoot = System.getProperty("advisor.experiment.workDir", "");
    String warehouse;
    String localDir = null;
    try {
      if (workRoot != null && !workRoot.isEmpty()) {
        java.nio.file.Path base = Paths.get(workRoot).toAbsolutePath();
        Files.createDirectories(base);
        warehouse = Files.createTempDirectory(base, "wh-").toUri().toString();
        localDir = Files.createTempDirectory(base, "sp-").toString();
      } else {
        warehouse = Files.createTempDirectory("sfc-advisor-warehouse").toUri().toString();
      }
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
    SparkSession.Builder b =
        SparkSession.builder()
            .master(master)
            .appName(app)
            .config("spark.ui.enabled", "false")
            .config("spark.driver.host", "127.0.0.1")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .config("spark.sql.adaptive.enabled", "false")
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.sql.warehouse.dir", warehouse);
    if (localDir != null) {
      b.config("spark.local.dir", localDir);
    }
    if (System.getProperty("os.name", "").toLowerCase(java.util.Locale.ROOT).contains("win")) {
      b.config("spark.hadoop.fs.file.impl", WindowsSafeLocalFileSystem.class.getName());
    }
    if (kryo) {
      b.config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
          .config("spark.kryo.registrationRequired", "true");
    }
    for (Map.Entry<String, String> e : extra.entrySet()) {
      b.config(e.getKey(), e.getValue());
    }
    return b.getOrCreate();
  }

  public static void stop(SparkSession spark) {
    if (spark != null) {
      spark.stop();
    }
    SparkSession.clearActiveSession();
    SparkSession.clearDefaultSession();
  }

  /**
   * id bigint; u int in [0, 100) with about 1% nulls; v double in [0, 50) with nulls, NaN, -0.0
   * and both infinities; w bigint in [-500, 500); s a string filler. Values are hashes of id, so
   * every run and partitioning sees the same rows.
   */
  public static Dataset<Row> withColumns(Dataset<Long> ids) {
    return ids.selectExpr(
        "id",
        "CASE WHEN pmod(hash(id, 4), 97) = 0 THEN NULL ELSE pmod(hash(id, 1), 100) END AS u",
        "CASE pmod(hash(id, 2), 40) WHEN 0 THEN NULL WHEN 1 THEN CAST('NaN' AS DOUBLE)"
            + " WHEN 2 THEN CAST('-0.0' AS DOUBLE) WHEN 3 THEN CAST('Infinity' AS DOUBLE)"
            + " WHEN 4 THEN CAST('-Infinity' AS DOUBLE)"
            + " ELSE CAST(pmod(hash(id, 3), 5000) AS DOUBLE) / 100 END AS v",
        "CAST(pmod(hash(id, 5), 1000) - 500 AS BIGINT) AS w",
        "concat('row-', CAST(id AS STRING)) AS s");
  }

  /**
   * 8 uneven input partitions: partition 0 keeps every 5th of its 500 ids, partition 2 is empty
   * and the other six hold 500 rows each (3100 rows).
   */
  public static Dataset<Row> table(SparkSession spark) {
    return withColumns(
        spark
            .range(0, 4000, 1, 8)
            .filter("(id >= 500 OR pmod(id, 5) = 0) AND NOT (id >= 1000 AND id < 1500)"));
  }

  public static int partitions(Dataset<Row> data) {
    return data.queryExecution().toRdd().getNumPartitions();
  }

  /** The rows of each input partition, in order, as the in-memory tasks of a local run. */
  public static List<Rows> tasks(Dataset<Row> data, String a, String b) {
    ColumnType ta = SparkLayoutAdvisor.columnTypes(data.schema(), a)[0];
    ColumnType tb = SparkLayoutAdvisor.columnTypes(data.schema(), b)[0];
    List<Rows> out = new ArrayList<>();
    for (int i = 0; i < partitions(data); i++) {
      out.add(new Rows());
    }
    for (Row r : data.select(spark_partition_id(), col(a), col(b)).collectAsList()) {
      boolean aNull = r.isNullAt(1);
      boolean bNull = r.isNullAt(2);
      out.get(r.getInt(0))
          .add(aNull ? 0 : payload(r, 1, ta), aNull, bNull ? 0 : payload(r, 2, tb), bNull);
    }
    return out;
  }

  public static long payload(Row r, int i, ColumnType type) {
    switch (type) {
      case INT:
        return r.getInt(i);
      case LONG:
        return r.getLong(i);
      case FLOAT:
        return Double.doubleToRawLongBits(r.getFloat(i));
      default:
        return Double.doubleToRawLongBits(r.getDouble(i));
    }
  }

  public static List<String> events(List<String> lines) {
    List<String> out = new ArrayList<>();
    for (String line : lines) {
      out.add(((Map<?, ?>) Json.parse(line)).get("event").toString());
    }
    return out;
  }

  /** Request over (u, v) with a weighted range workload, for {@code hudi}, {@code iceberg} or {@code delta}. */
  public static AdvisorRequest.Builder request(String system, StructType schema) {
    String[] columns = {"u", "v"};
    ColumnType[] types = SparkLayoutAdvisor.columnTypes(schema, columns);
    Workload workload =
        Workload.parseText(
            "u >= 10 AND u < 20\n"
                + "2 | u >= 40 AND u < 45 AND v >= 10 AND v < 20\n"
                + "v BETWEEN 30 AND 31.5\n"
                + "u = 77\n",
            columns,
            types);
    AdvisorRequest.Builder b =
        AdvisorRequest.builder().sparkVersion(SPARK_VERSION).workload(workload);
    switch (system) {
      case "hudi":
        return b.system("hudi", engineVersion("hudi"))
            .table("db.h")
            .hudi(SparkLayoutAdvisor.hudiSchemaPositions(schema, "u", "v"))
            .writer(new WriterSpec(4, 400, 100, UnitLevel.FILE, false));
      case "iceberg":
        return b.system("iceberg", engineVersion("iceberg"))
            .table("db.i")
            .writer(new WriterSpec(4, 0, 100, UnitLevel.ROW_GROUP, true));
      case "delta":
        return b.system("delta", engineVersion("delta"))
            .table("db.d")
            .delta(64, 100)
            .writer(new WriterSpec(4, 400, 100, UnitLevel.FILE, false));
      default:
        throw new IllegalArgumentException(system);
    }
  }

  /** Engine release under test, from the POM via surefire ({@code advisor.it.<system>.version}). */
  public static String engineVersion(String system) {
    String key = "advisor.it." + system + ".version";
    String v = System.getProperty(key);
    if (v == null || v.isEmpty()) {
      throw new IllegalStateException("run the tests through Maven or set -D" + key);
    }
    return v;
  }

  /** Whether the built-in capability map offers {@code methodId} for the engine and Spark under test. */
  public static boolean supported(String system, String methodId) {
    return CapabilityRegistry.builtin()
        .resolve(
            system,
            engineVersion(system),
            Collections.singletonMap("spark", SPARK_VERSION),
            null,
            Collections.emptyList(),
            Collections.emptyList())
        .supported
        .stream()
        .anyMatch(m -> m.id.equals(methodId));
  }

  /** Decision JSON without the per-run decision id, timestamp and log session. */
  public static String normalized(Decision d, OperationLog log) {
    return Json.write(d.toJson())
        .replace(d.decisionId, "<decision>")
        .replace(d.timestamp, "<timestamp>")
        .replace(log.session(), "<session>");
  }

  /**
   * Advises on the Dataset with Spark and on its collected partitions in memory, asserts that both
   * decisions and logs agree, and returns the Spark decision.
   */
  public static Decision assertSparkMatchesLocal(Dataset<Row> data, AdvisorRequest request) {
    OperationLog sparkLog = OperationLog.inMemory();
    Decision viaSpark = SparkLayoutAdvisor.advise(data, request, sparkLog);
    OperationLog localLog = OperationLog.inMemory();
    Decision local = LayoutAdvisor.adviseLocal(request, tasks(data, "u", "v"), localLog);
    assertEquals(normalized(local, localLog), normalized(viaSpark, sparkLog));

    List<String> expected = events(localLog.lines());
    expected.add(expected.indexOf("capability.resolve") + 1, "input");
    assertEquals(expected, events(sparkLog.lines()));
    Map<?, ?> input = lastEvent(sparkLog.lines(), "input");
    assertEquals("spark", input.get("source"));
    assertEquals(partitions(data), ((Number) input.get("partitions")).intValue());
    return viaSpark;
  }

  /** Last logged event with the given name. */
  public static Map<?, ?> lastEvent(List<String> lines, String name) {
    Map<?, ?> found = null;
    for (String line : lines) {
      Map<?, ?> e = (Map<?, ?>) Json.parse(line);
      if (name.equals(e.get("event"))) {
        found = e;
      }
    }
    return found;
  }

  /** Parquet data files under {@code dir}, recursively, skipping hidden and metadata entries. */
  public static List<String> parquetFiles(String dir) {
    try (Stream<java.nio.file.Path> s = Files.walk(Paths.get(dir))) {
      return s.filter(Files::isRegularFile)
          .filter(
              p -> {
                for (java.nio.file.Path part : Paths.get(dir).relativize(p)) {
                  String n = part.toString();
                  if (n.startsWith(".") || n.startsWith("_")) {
                    return false;
                  }
                }
                return p.getFileName().toString().endsWith(".parquet");
              })
          .map(java.nio.file.Path::toString)
          .sorted()
          .collect(Collectors.toList());
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
  }

  /** The request's two columns from every Parquet data file under {@code dir}. */
  public static List<ParquetUnits> parquetUnits(String dir, AdvisorRequest req) {
    return parquetUnits(parquetFiles(dir), req);
  }

  /** The request's two columns from the given files (paths or {@code file:} URIs). */
  public static List<ParquetUnits> parquetUnits(List<String> files, AdvisorRequest req) {
    return ParquetUnits.readAll(files, req.column(0), req.type(0), req.column(1), req.type(1));
  }

  /** Total size in bytes of local files given as paths or {@code file:} URIs (Windows-safe). */
  public static long bytes(List<String> files) {
    long total = 0;
    org.apache.hadoop.conf.Configuration conf = new org.apache.hadoop.conf.Configuration();
    try {
      for (String f : files) {
        org.apache.hadoop.fs.Path hp = new org.apache.hadoop.fs.Path(f);
        total += hp.getFileSystem(conf).getFileStatus(hp).getLen();
      }
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
    return total;
  }
}
