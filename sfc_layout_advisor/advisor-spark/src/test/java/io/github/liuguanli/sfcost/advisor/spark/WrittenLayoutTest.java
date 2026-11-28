package io.github.liuguanli.sfcost.advisor.spark;

import static org.apache.spark.sql.functions.col;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.liuguanli.sfcost.advisor.AdviceSession;
import io.github.liuguanli.sfcost.advisor.AdvisorRequest;
import io.github.liuguanli.sfcost.advisor.CandidateResult;
import io.github.liuguanli.sfcost.advisor.Decision;
import io.github.liuguanli.sfcost.advisor.LayoutAdvisor;
import io.github.liuguanli.sfcost.advisor.log.OperationLog;
import io.github.liuguanli.sfcost.advisor.score.Guarantee;
import io.github.liuguanli.sfcost.advisor.sketch.LayoutModel;
import io.github.liuguanli.sfcost.advisor.writer.UnitLevel;
import io.github.liuguanli.sfcost.advisor.writer.WriterSpec;
import java.nio.file.Path;
import java.util.List;
import java.util.Map;
import org.apache.spark.sql.Column;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

/**
 * Plain Spark Parquet files checked with the helpers the engine tests use: the reader sees the
 * written row groups, the score of one sorted file bounds the row groups a reader keeps, and
 * {@code adviseTable} measures the existing files however the scan packs or splits them.
 */
class WrittenLayoutTest {
  private static SparkSession spark;

  @BeforeAll
  static void start() {
    spark = SparkTestSupport.start("written-layout", false);
  }

  @AfterAll
  static void stop() {
    SparkTestSupport.stop(spark);
  }

  private static Column[] order(List<String> columns) {
    return columns.stream().map(c -> col(c).asc_nulls_first()).toArray(Column[]::new);
  }

  @Test
  void scoreBoundsTheRowGroupsOfOneSortedFile(@TempDir Path dir) {
    Dataset<Row> data = SparkTestSupport.withColumns(spark.range(0, 2000, 1, 4));
    AdvisorRequest req =
        SparkTestSupport.request("iceberg", data.schema())
            .writer(new WriterSpec(1, 0, 100, UnitLevel.ROW_GROUP, true))
            .allow("iceberg.write.ordered.linear")
            .minImprovement(0)
            .build();
    try (AdviceSession session = LayoutAdvisor.open(req, OperationLog.inMemory())) {
      Decision d = SparkLayoutAdvisor.advise(data, session);
      CandidateResult chosen = d.chosen;
      assertEquals("iceberg.write.ordered.linear", chosen.methodId);
      assertEquals(Guarantee.UPPER_BOUND, chosen.guarantee);
      LayoutModel model = session.modelOf(chosen);

      String sorted = dir.resolve("sorted").toString();
      data.coalesce(1)
          .sortWithinPartitions(order(chosen.columns))
          .write()
          .option("parquet.block.size", "1")
          .parquet(sorted);
      List<ParquetUnits> files = SparkTestSupport.parquetUnits(sorted, req);
      assertEquals(1, files.size());
      ParquetUnits f = files.get(0);
      assertEquals(2000, f.rows.size());
      assertEquals(20, f.rowGroups());
      for (int g = 0; g < f.rowGroups(); g++) {
        assertEquals(100, f.rowGroupEnds[g] - f.rowGroupStart(g));
      }
      assertEquals(-1, LayoutChecks.firstDescent(model, f.rows));
      assertEquals(chosen.units, LayoutChecks.units(files, UnitLevel.ROW_GROUP));
      long[] kept = LayoutChecks.kept(req.workload, files, UnitLevel.ROW_GROUP);
      for (int q = 0; q < kept.length; q++) {
        assertTrue(kept[q] <= chosen.v[q], "query " + q + ": " + kept[q] + " > " + chosen.v[q]);
      }
      Map<String, Object> report = LayoutChecks.report("spark", req, d, model, files);
      assertEquals(0, report.get("unsortedFiles"));
      assertEquals(LayoutChecks.weighted(req.workload, kept), report.get("actualScore"));

      // Negative control: the same rows unsorted keep more row groups than the sorted score.
      String unsorted = dir.resolve("unsorted").toString();
      data.coalesce(1).write().option("parquet.block.size", "1").parquet(unsorted);
      List<ParquetUnits> raw = SparkTestSupport.parquetUnits(unsorted, req);
      assertTrue(LayoutChecks.firstDescent(model, raw.get(0).rows) > 0);
      double rawScore =
          LayoutChecks.weighted(
              req.workload, LayoutChecks.kept(req.workload, raw, UnitLevel.ROW_GROUP));
      assertTrue(rawScore > chosen.score, rawScore + " <= " + chosen.score);
    }
  }

  @Test
  void adviseTableMeasuresTheFilesNotTheScanTasks(@TempDir Path dir) {
    Dataset<Row> data = SparkTestSupport.withColumns(spark.range(0, 3000, 1, 4));
    String packed = dir.resolve("packed").toString();
    data.write().option("parquet.block.size", "1").parquet(packed);
    String split = dir.resolve("split").toString();
    data.coalesce(1).write().option("parquet.block.size", "1").parquet(split);
    long splitBytes = SparkTestSupport.bytes(SparkTestSupport.parquetFiles(split));

    // packed: the 4 small files share one scan task; split: the large file spans >= 4 tasks.
    String[][] cases = {
      {packed, "1g", "1"}, {split, Long.toString(splitBytes / 4 + 1), null},
    };
    for (String[] c : cases) {
      spark.conf().set("spark.sql.files.maxPartitionBytes", c[1]);
      spark.conf().set("spark.sql.files.openCostInBytes", "1");
      if (c[2] != null) {
        spark.conf().set("spark.sql.files.minPartitionNum", c[2]);
      }
      try {
        Dataset<Row> table = spark.read().parquet(c[0]);
        int tasks = SparkTestSupport.partitions(table);
        assertTrue(c[0].equals(packed) ? tasks == 1 : tasks >= 4, c[0] + ": " + tasks + " tasks");
        for (UnitLevel level : UnitLevel.values()) {
          AdvisorRequest req =
              SparkTestSupport.request("iceberg", table.schema())
                  .writer(new WriterSpec(1, 0, 100, level, true))
                  .minImprovement(0)
                  .build();
          List<ParquetUnits> files = SparkTestSupport.parquetUnits(c[0], req);
          String at = c[0] + " " + level;
          Decision d = SparkLayoutAdvisor.adviseTable(table, req, OperationLog.inMemory());
          assertEquals(LayoutChecks.units(files, level), d.asIs.units, at);
          assertArrayEquals(LayoutChecks.kept(req.workload, files, level), d.asIs.v, at);
          assertEquals(files.size(), d.stats.get("existingFiles"), at);
          assertEquals(level == UnitLevel.FILE, d.asIs.unitsExact, at);
          if (level == UnitLevel.FILE) {
            assertEquals(Guarantee.UPPER_BOUND, d.asIs.guarantee, at);
            // advise() models a write of the scan tasks instead: one file per non-empty task.
            Decision write = SparkLayoutAdvisor.advise(table, req, OperationLog.inMemory());
            assertTrue(write.asIs.units != files.size(), at + ": " + write.asIs.units);
          }
        }
      } finally {
        spark.conf().unset("spark.sql.files.maxPartitionBytes");
        spark.conf().unset("spark.sql.files.openCostInBytes");
        spark.conf().unset("spark.sql.files.minPartitionNum");
      }
    }
  }

  @Test
  void overlapSeparatesRangesFromInterleavedFiles(@TempDir Path dir) {
    Dataset<Row> data = SparkTestSupport.withColumns(spark.range(0, 2000, 1, 4));
    AdvisorRequest req =
        SparkTestSupport.request("iceberg", data.schema())
            .allow("iceberg.write.ordered.linear")
            .minImprovement(0)
            .build();
    try (AdviceSession session = LayoutAdvisor.open(req, OperationLog.inMemory())) {
      Decision d = SparkLayoutAdvisor.advise(data, session);
      LayoutModel model = session.modelOf(d.chosen);
      Column[] order = order(d.chosen.columns);
      String ranges = dir.resolve("ranges").toString();
      data.repartitionByRange(4, order).sortWithinPartitions(order).write().parquet(ranges);
      List<ParquetUnits> files = SparkTestSupport.parquetUnits(ranges, req);
      assertEquals(4, files.size());
      assertNull(LayoutChecks.overlap(model, files));
      for (ParquetUnits f : files) {
        assertEquals(-1, LayoutChecks.firstDescent(model, f.rows));
      }
      String mixed = dir.resolve("mixed").toString();
      data.repartition(4).sortWithinPartitions(order).write().parquet(mixed);
      assertNotNull(LayoutChecks.overlap(model, SparkTestSupport.parquetUnits(mixed, req)));
    }
  }
}
