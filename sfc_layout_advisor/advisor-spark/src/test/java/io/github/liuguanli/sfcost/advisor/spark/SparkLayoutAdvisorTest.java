package io.github.liuguanli.sfcost.advisor.spark;

import static io.github.liuguanli.sfcost.advisor.spark.SparkTestSupport.assertSparkMatchesLocal;
import static io.github.liuguanli.sfcost.advisor.spark.SparkTestSupport.lastEvent;
import static io.github.liuguanli.sfcost.advisor.spark.SparkTestSupport.normalized;
import static io.github.liuguanli.sfcost.advisor.spark.SparkTestSupport.partitions;
import static io.github.liuguanli.sfcost.advisor.spark.SparkTestSupport.payload;
import static io.github.liuguanli.sfcost.advisor.spark.SparkTestSupport.request;
import static io.github.liuguanli.sfcost.advisor.spark.SparkTestSupport.table;
import static io.github.liuguanli.sfcost.advisor.spark.SparkTestSupport.withColumns;
import static org.apache.spark.sql.functions.col;
import static org.apache.spark.sql.functions.spark_partition_id;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.liuguanli.sfcost.advisor.AdviceSession;
import io.github.liuguanli.sfcost.advisor.AdvisorRequest;
import io.github.liuguanli.sfcost.advisor.Decision;
import io.github.liuguanli.sfcost.advisor.LayoutAdvisor;
import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import io.github.liuguanli.sfcost.advisor.data.Ordinals;
import io.github.liuguanli.sfcost.advisor.keys.RangeBounds;
import io.github.liuguanli.sfcost.advisor.log.OperationLog;
import io.github.liuguanli.sfcost.advisor.query.Workload;
import io.github.liuguanli.sfcost.advisor.sketch.DomainStats;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.apache.spark.api.java.JavaSparkContext;
import org.apache.spark.sql.AnalysisException;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.types.DataType;
import org.apache.spark.sql.types.DataTypes;
import org.apache.spark.sql.types.StructType;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** Runs under Kryo with registration required; {@link JavaSerializerTest} covers the default. */
class SparkLayoutAdvisorTest {
  private static SparkSession spark;

  @BeforeAll
  static void startSpark() {
    spark = SparkTestSupport.start("advisor-kryo", true);
  }

  @AfterAll
  static void stopSpark() {
    SparkTestSupport.stop(spark);
  }

  @ParameterizedTest
  @ValueSource(strings = {"hudi", "iceberg", "delta"})
  void sparkPassesGiveTheLocalDecision(String system) {
    Dataset<Row> data = table(spark);
    assertEquals(8, partitions(data));
    Decision d = assertSparkMatchesLocal(data, request(system, data.schema()).build());
    assertEquals(3100L, ((Number) d.stats.get("rows")).longValue());
    // Partition 2 is empty and writes nothing.
    assertEquals(7, ((Number) d.stats.get("inputTasks")).intValue());
    assertTrue(d.ranked.size() > 2, d.ranked.toString());
  }

  @Test
  void datasetWithoutPartitionsGivesTheLocalDecision() {
    StructType schema = table(spark).schema();
    Dataset<Row> empty =
        spark.createDataFrame(
            JavaSparkContext.fromSparkContext(spark.sparkContext()).<Row>emptyRDD(), schema);
    assertEquals(0, partitions(empty));
    AdvisorRequest request = request("iceberg", schema).build();
    OperationLog sparkLog = OperationLog.inMemory();
    Decision viaSpark = SparkLayoutAdvisor.advise(empty, request, sparkLog);
    OperationLog localLog = OperationLog.inMemory();
    Decision local = LayoutAdvisor.adviseLocal(request, Collections.emptyList(), localLog);
    assertEquals(normalized(local, localLog), normalized(viaSpark, sparkLog));
    assertTrue(viaSpark.chosen.isAsIs(), viaSpark.reason);
  }

  /**
   * Delta's range_partition_id runs Spark's RangePartitioner over the non-null values, as
   * repartitionByRange does. Whenever Spark samples every value (count <= min(hint * n, 1e6)),
   * {@link RangeBounds} must give each value Spark's partition id. With the smallest such hint
   * the skewed layout's large partition exceeds its per-partition sample and is resampled.
   */
  @Test
  void rangeBoundsMatchSparkRangePartitioner() {
    Map<String, Dataset<Row>> layouts = new LinkedHashMap<>();
    layouts.put("even", withColumns(spark.range(0, 3000, 1, 6)));
    layouts.put(
        "skewed",
        withColumns(spark.range(0, 3000, 1, 8).filter("id >= 2625 OR pmod(id, 10) = 0")));
    layouts.put("single", withColumns(spark.range(0, 3000, 1, 1)));
    String hintKey = "spark.sql.execution.rangeExchange.sampleSizePerPartition";
    int checked = 0;
    int maxBounds = 0;
    try {
      for (Map.Entry<String, Dataset<Row>> layout : layouts.entrySet()) {
        for (String c : new String[] {"u", "v", "w"}) {
          Dataset<Row> nonNull = layout.getValue().select(col(c)).filter(col(c).isNotNull());
          ColumnType type = SparkLayoutAdvisor.columnTypes(nonNull.schema(), c)[0];
          long count = nonNull.count();
          for (int n : new int[] {1, 2, 7, 200}) {
            for (long hint : new long[] {(count + n - 1) / n, 100}) {
              if (count > Math.min(hint * n, 1_000_000L)) {
                continue;
              }
              spark.conf().set(hintKey, hint);
              List<Row> got =
                  nonNull
                      .repartitionByRange(n, col(c))
                      .select(col(c), spark_partition_id())
                      .collectAsList();
              assertEquals(count, got.size());
              long[] ordinals = new long[got.size()];
              for (int i = 0; i < ordinals.length; i++) {
                ordinals[i] = Ordinals.of(type, payload(got.get(i), 0, type));
              }
              long[] sorted = ordinals.clone();
              Arrays.sort(sorted);
              RangeBounds bounds = RangeBounds.determine(sorted, n);
              maxBounds = Math.max(maxBounds, bounds.size());
              for (int i = 0; i < ordinals.length; i++) {
                Row r = got.get(i);
                String where = layout.getKey() + " " + c + "=" + r.get(0) + " n=" + n + " hint=" + hint;
                assertEquals(r.getInt(1), bounds.rangeId(ordinals[i], false), where);
              }
              checked++;
            }
          }
        }
      }
    } finally {
      spark.conf().unset(hintKey);
    }
    assertTrue(checked >= 36, "checked " + checked);
    // Spark switches from a linear scan to binary search above 128 bounds.
    assertTrue(maxBounds > 128, "max bounds " + maxBounds);
  }

  @Test
  void onlyEngineCompatibleColumnTypesAreModelled() {
    assertEquals(ColumnType.INT, SparkLayoutAdvisor.columnType(DataTypes.IntegerType));
    assertEquals(ColumnType.LONG, SparkLayoutAdvisor.columnType(DataTypes.LongType));
    assertEquals(ColumnType.FLOAT, SparkLayoutAdvisor.columnType(DataTypes.FloatType));
    assertEquals(ColumnType.DOUBLE, SparkLayoutAdvisor.columnType(DataTypes.DoubleType));
    DataType[] unsupported = {
      DataTypes.ByteType,
      DataTypes.ShortType,
      DataTypes.createDecimalType(10, 2),
      DataTypes.DateType,
      DataTypes.TimestampType,
      DataTypes.StringType
    };
    for (DataType t : unsupported) {
      IllegalArgumentException e =
          assertThrows(IllegalArgumentException.class, () -> SparkLayoutAdvisor.columnType(t));
      assertTrue(e.getMessage().contains(t.simpleString()), e.getMessage());
    }
  }

  @Test
  void hudiSchemaPositionsSkipMetaColumns() {
    StructType schema = new StructType();
    for (String meta : SparkLayoutAdvisor.HUDI_META_COLUMNS) {
      schema = schema.add(meta, DataTypes.StringType);
    }
    schema = schema.add("id", DataTypes.LongType).add("v", DataTypes.DoubleType);
    schema = schema.add("u", DataTypes.IntegerType);
    assertArrayEquals(new int[] {2, 1}, SparkLayoutAdvisor.hudiSchemaPositions(schema, "u", "v"));
    StructType s = schema;
    assertThrows(
        IllegalArgumentException.class, () -> SparkLayoutAdvisor.hudiSchemaPositions(s, "u", "x"));
  }

  @Test
  void columnsMustMatchByExactNameAndType() {
    Dataset<Row> data = table(spark);
    String[] cols = {"u", "v"};
    AdvisorRequest wrongType =
        request("iceberg", data.schema())
            .workload(
                Workload.parseText(
                    "u >= 1", cols, new ColumnType[] {ColumnType.LONG, ColumnType.DOUBLE}))
            .build();
    IllegalArgumentException e =
        assertThrows(
            IllegalArgumentException.class,
            () -> SparkLayoutAdvisor.advise(data, wrongType, OperationLog.inMemory()));
    assertTrue(e.getMessage().contains("declares LONG"), e.getMessage());

    AdvisorRequest wrongCase =
        request("iceberg", data.schema())
            .workload(
                Workload.parseText(
                    "U >= 1",
                    new String[] {"U", "v"},
                    new ColumnType[] {ColumnType.INT, ColumnType.DOUBLE}))
            .build();
    e =
        assertThrows(
            IllegalArgumentException.class,
            () -> SparkLayoutAdvisor.advise(data, wrongCase, OperationLog.inMemory()));
    assertTrue(e.getMessage().contains("exact name 'u'"), e.getMessage());
  }

  @Test
  void sessionKryoRejectsAdvisorObjects() {
    // Negative control: under this session's serializer, any advisor object shipped as-is fails.
    assertEquals(
        "org.apache.spark.serializer.KryoSerializer",
        spark.sparkContext().getConf().get("spark.serializer"));
    JavaSparkContext jsc = JavaSparkContext.fromSparkContext(spark.sparkContext());
    DomainStats stats = new DomainStats(ColumnType.INT, ColumnType.DOUBLE, 10, 1);
    Exception e = assertThrows(Exception.class, () -> jsc.broadcast(stats));
    StringBuilder chain = new StringBuilder();
    for (Throwable t = e; t != null; t = t.getCause()) {
      chain.append(t).append('\n');
    }
    assertTrue(chain.toString().contains("not registered"), chain.toString());
  }

  @Test
  void adaptiveExecutionAdvisesOnTheFinalPartitions() {
    String aqe = "spark.sql.adaptive.enabled";
    spark.conf().set(aqe, "true");
    try {
      Dataset<Row> data = table(spark).repartition(col("u"));
      OperationLog log = OperationLog.inMemory();
      Decision d = SparkLayoutAdvisor.advise(data, request("iceberg", data.schema()).build(), log);
      assertEquals(3100L, ((Number) d.stats.get("rows")).longValue());
      int input = ((Number) lastEvent(log.lines(), "input").get("partitions")).intValue();
      assertTrue(input >= 1 && input <= 8, "input partitions " + input);
      assertTrue(((Number) d.stats.get("inputTasks")).intValue() <= input);
    } finally {
      spark.conf().set(aqe, "false");
    }
  }

  @Test
  void applySetsSessionConfUntilClosed() {
    Dataset<Row> data = table(spark);
    AdvisorRequest request =
        request("hudi", data.schema()).allow("hudi.bulk_insert.linear").minImprovement(0).build();
    OperationLog log = OperationLog.inMemory();
    String coalesce = "spark.sql.adaptive.coalescePartitions.enabled";
    try (AdviceSession session = LayoutAdvisor.open(request, log)) {
      Decision d = SparkLayoutAdvisor.advise(data, session);
      assertEquals("hudi.bulk_insert.linear", d.chosen.methodId, d.reason);
      assertEquals("8", spark.conf().get("spark.sql.shuffle.partitions"));
      assertFalse(spark.conf().contains(coalesce));
      try (SparkLayoutAdvisor.Applied applied = SparkLayoutAdvisor.apply(spark, session, d)) {
        assertEquals("4", spark.conf().get("spark.sql.shuffle.partitions"));
        assertEquals("false", spark.conf().get(coalesce));
        Map<String, String> options = applied.writeOptions();
        assertEquals("bulk_insert", options.get("hoodie.datasource.write.operation"));
        assertEquals(d.decisionId, options.get("sfc.layout.decision-id"));
      }
      assertEquals("8", spark.conf().get("spark.sql.shuffle.partitions"));
      assertFalse(spark.conf().contains(coalesce));
    }
    Map<?, ?> applied = lastEvent(log.lines(), "apply");
    assertEquals(Boolean.TRUE, applied.get("success"));
    assertEquals("WRITE", applied.get("phase"));
    assertEquals(
        Arrays.asList("spark.sql.shuffle.partitions", coalesce), applied.get("sessionConf"));
  }

  @Test
  void failedStatementRestoresConfAndIsLogged() {
    Dataset<Row> data = table(spark);
    AdvisorRequest request =
        request("delta", data.schema()).allow("delta.optimize.zorder").minImprovement(0).build();
    OperationLog log = OperationLog.inMemory();
    String userMetadata = "spark.databricks.delta.commitInfo.userMetadata";
    try (AdviceSession session = LayoutAdvisor.open(request, log)) {
      Decision d = SparkLayoutAdvisor.advise(data, session);
      assertEquals("delta.optimize.zorder", d.chosen.methodId, d.reason);
      assertTrue(d.config.sessionConf.containsKey(userMetadata));
      // Plain Spark has no OPTIMIZE: the statement fails as it would without Delta's extension.
      Exception e =
          assertThrows(Exception.class, () -> SparkLayoutAdvisor.apply(spark, session, d));
      assertTrue(e instanceof AnalysisException, e.toString());
      assertFalse(spark.conf().contains(userMetadata));
    }
    Map<?, ?> applied = lastEvent(log.lines(), "apply");
    assertEquals(Boolean.FALSE, applied.get("success"));
    assertTrue(applied.get("error").toString().contains("ParseException"), applied.toString());
    assertEquals(Collections.emptyList(), applied.get("statements"));
  }

  @Test
  void asIsDecisionChangesNothing() {
    Dataset<Row> data = table(spark);
    AdvisorRequest request = request("iceberg", data.schema()).minImprovement(0.999).build();
    OperationLog log = OperationLog.inMemory();
    try (AdviceSession session = LayoutAdvisor.open(request, log)) {
      Decision d = SparkLayoutAdvisor.advise(data, session);
      assertTrue(d.chosen.isAsIs(), d.reason);
      try (SparkLayoutAdvisor.Applied applied = SparkLayoutAdvisor.apply(spark, session, d)) {
        assertTrue(applied.writeOptions().isEmpty());
      }
    }
    Map<?, ?> applied = lastEvent(log.lines(), "apply");
    assertEquals(Boolean.TRUE, applied.get("success"));
    assertEquals("AS_IS", applied.get("phase"));
  }
}
