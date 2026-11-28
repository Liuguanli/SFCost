package io.github.liuguanli.sfcost.advisor.emit;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.liuguanli.sfcost.advisor.capability.CapabilityRegistry;
import io.github.liuguanli.sfcost.advisor.capability.Method;
import io.github.liuguanli.sfcost.advisor.json.Json;
import io.github.liuguanli.sfcost.advisor.record.DecisionRecord;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.Map;
import org.junit.jupiter.api.Test;

class EmittersTest {
  private static final CapabilityRegistry REGISTRY = CapabilityRegistry.builtin();
  private static final DecisionRecord RECORD;

  static {
    Map<String, String> p = new LinkedHashMap<>();
    p.put("decision-id", "d-1");
    p.put("method", "m");
    p.put("note", "it's");
    RECORD = new DecisionRecord(p);
  }

  private static LayoutConfig emit(String methodId, String catalog, int tasks, Long bytes) {
    Method m = REGISTRY.method(methodId);
    Emitters.Context ctx =
        new Emitters.Context("db.t", catalog, Arrays.asList("u", "v"), tasks, bytes, RECORD);
    return Emitters.emit(m, ctx);
  }

  @Test
  void hudiBulkInsertLinearPinsTheTaskCount() {
    LayoutConfig c = emit("hudi.bulk_insert.linear", null, 4, null);
    assertEquals("bulk_insert", c.writeOptions.get("hoodie.datasource.write.operation"));
    assertEquals(
        "org.apache.hudi.execution.bulkinsert.RowCustomColumnsSortPartitioner",
        c.writeOptions.get("hoodie.bulkinsert.user.defined.partitioner.class"));
    assertEquals("u,v", c.writeOptions.get("hoodie.bulkinsert.user.defined.partitioner.sort.columns"));
    assertEquals("4", c.writeOptions.get("hoodie.bulkinsert.shuffle.parallelism"));
    assertEquals("4", c.sessionConf.get("spark.sql.shuffle.partitions"));
    assertEquals("false", c.sessionConf.get("spark.sql.adaptive.coalescePartitions.enabled"));
    assertEquals("sfc.layout.", c.writeOptions.get("hoodie.datasource.write.commitmeta.key.prefix"));
    assertEquals("d-1", c.writeOptions.get("sfc.layout.decision-id"));
    assertTrue(c.statements.isEmpty());
  }

  @Test
  void hudiBulkInsertCurvesNameTheStrategy() {
    LayoutConfig z = emit("hudi.bulk_insert.zorder", null, 2, null);
    assertEquals(
        "org.apache.hudi.execution.bulkinsert.RowSpatialCurveSortPartitioner",
        z.writeOptions.get("hoodie.bulkinsert.user.defined.partitioner.class"));
    assertEquals("z-order", z.writeOptions.get("hoodie.layout.optimize.strategy"));
    assertEquals("u,v", z.writeOptions.get("hoodie.clustering.plan.strategy.sort.columns"));
    assertFalse(z.sessionConf.containsKey("spark.sql.shuffle.partitions"));
    LayoutConfig h = emit("hudi.bulk_insert.hilbert", null, 2, null);
    assertEquals("hilbert", h.writeOptions.get("hoodie.layout.optimize.strategy"));
  }

  @Test
  void hudiClusteringSizesOneGroupWhenTheTableSizeIsKnown() {
    LayoutConfig c = emit("hudi.clustering.zorder", null, 4, 1000L);
    assertEquals(1, c.statements.size());
    String sql = c.statements.get(0);
    assertTrue(sql.startsWith("CALL run_clustering(table => 'db.t', order => 'u,v'"), sql);
    assertTrue(sql.contains("order_strategy => 'z-order'"), sql);
    assertTrue(sql.contains("hoodie.clustering.plan.strategy.target.file.max.bytes=333"), sql);
    assertTrue(sql.contains("hoodie.clustering.plan.strategy.max.num.groups=1"), sql);
    assertFalse(c.sessionConf.containsKey("spark.sql.shuffle.partitions"));
    assertFalse(c.notes.stream().anyMatch(n -> n.startsWith("tableBytes too small")));
    LayoutConfig unknown = emit("hudi.clustering.linear", null, 4, null);
    assertFalse(unknown.statements.get(0).contains("options"));
    assertTrue(unknown.statements.get(0).contains("order_strategy => 'linear'"));
    assertTrue(unknown.notes.stream().anyMatch(n -> n.startsWith("tableBytes unknown")));
    assertEquals("4", unknown.sessionConf.get("spark.sql.shuffle.partitions"));
    assertEquals("false", unknown.sessionConf.get("spark.sql.adaptive.coalescePartitions.enabled"));
  }

  @Test
  void hudiClusteringTargetIsTheLargestThatKeepsTheFileCount() {
    for (long bytes = 1; bytes <= 400; bytes++) {
      for (int tasks = 1; tasks <= 8; tasks++) {
        long target = Emitters.hudiClusteringTarget(bytes, tasks);
        long files = (bytes + target - 1) / target;
        if (bytes >= (long) tasks * (tasks - 1)) {
          assertEquals(tasks, files, bytes + "/" + tasks);
          if (tasks > 1) {
            long next = target + 1;
            assertTrue((bytes + next - 1) / next < tasks, bytes + "/" + tasks);
          }
        }
        assertTrue(files <= tasks, bytes + "/" + tasks);
      }
    }
  }

  @Test
  void icebergLocalOrderDisablesTheRangeShuffle() {
    LayoutConfig c = emit("iceberg.write.locally_ordered.linear", "cat", 3, null);
    assertEquals(
        "ALTER TABLE db.t WRITE LOCALLY ORDERED BY u ASC NULLS FIRST, v ASC NULLS FIRST",
        c.statements.get(0));
    assertEquals(
        "ALTER TABLE db.t SET TBLPROPERTIES ('write.distribution-mode'='none')", c.statements.get(1));
    assertTrue(c.statements.get(2).contains("'sfc.layout.decision-id'='d-1'"), c.statements.get(2));
    assertTrue(c.statements.get(2).contains("'sfc.layout.note'='it\\'s'"), c.statements.get(2));
    assertEquals("d-1", c.writeOptions.get("snapshot-property.sfc.layout.decision-id"));
    assertTrue(c.sessionConf.isEmpty());

    LayoutConfig g = emit("iceberg.write.ordered.linear", null, 3, null);
    assertEquals(
        "ALTER TABLE db.t WRITE ORDERED BY u ASC NULLS FIRST, v ASC NULLS FIRST", g.statements.get(0));
    assertEquals("3", g.sessionConf.get("spark.sql.shuffle.partitions"));
    assertEquals(
        "false", g.sessionConf.get("spark.sql.adaptive.optimizeSkewsInRebalancePartitions.enabled"));
  }

  @Test
  void icebergRewriteBuildsTheProcedureCall() {
    LayoutConfig c = emit("iceberg.rewrite.zorder", "local", 3, 1000L);
    assertEquals(
        "CALL local.system.rewrite_data_files(table => 'db.t', strategy => 'sort',"
            + " sort_order => 'zorder(u,v)', options => map('rewrite-all', 'true',"
            + " 'min-input-files', '1', 'target-file-size-bytes', '333',"
            + " 'max-file-group-size-bytes', '1001'))",
        c.statements.get(0));
    assertTrue(c.statements.get(1).startsWith("ALTER TABLE local.db.t SET TBLPROPERTIES"));
    assertTrue(c.notes.isEmpty(), c.notes.toString());

    LayoutConfig small = emit("iceberg.rewrite.sort.linear", null, 4, 10L);
    assertTrue(small.statements.get(0).startsWith("CALL system.rewrite_data_files("));
    assertTrue(small.statements.get(0).contains("sort_order => 'u ASC NULLS FIRST, v ASC NULLS FIRST'"));
    assertTrue(small.notes.get(0).contains("too small"), small.notes.toString());
    LayoutConfig h = emit("iceberg.rewrite.hilbert", "local", 3, null);
    assertTrue(h.statements.get(0).contains("sort_order => 'hilbert(u,v)'"));
  }

  @Test
  void deltaStoresTheRecordInCommitInfo() {
    LayoutConfig z = emit("delta.optimize.zorder", null, 4, 4000L);
    assertEquals("OPTIMIZE db.t ZORDER BY (u, v)", z.statements.get(0));
    assertEquals("1000", z.sessionConf.get("spark.databricks.delta.optimize.maxFileSize"));
    Map<?, ?> meta =
        (Map<?, ?>) Json.parse(z.sessionConf.get("spark.databricks.delta.commitInfo.userMetadata"));
    assertEquals("d-1", meta.get("sfc.layout.decision-id"));
    assertEquals("1", meta.get("sfc.layout.version"));
    LayoutConfig liquid = emit("delta.liquid.hilbert", null, 4, null);
    assertEquals("ALTER TABLE db.t CLUSTER BY (u, v)", liquid.statements.get(0));
    assertEquals("OPTIMIZE db.t FULL", liquid.statements.get(1));
    assertTrue(liquid.notes.toString().contains("per ZCube"), liquid.notes.toString());
    String cube = "spark.databricks.delta.optimize.clustering.mergeStrategy.minCubeSize.targetCubeSize";
    assertEquals("4001", emit("delta.liquid.hilbert", null, 4, 4000L).sessionConf.get(cube));
    assertFalse(z.sessionConf.containsKey(cube));
    assertEquals("1000", z.sessionConf.get("spark.databricks.io.skipping.mdc.rangeId.max"));
    String sortWithinFiles = "spark.databricks.io.skipping.mdc.sortWithinFiles";
    assertFalse(z.sessionConf.containsKey(sortWithinFiles));
    assertFalse(liquid.sessionConf.containsKey(sortWithinFiles));
    LayoutConfig zs = emit("delta.optimize.zorder.sorted", null, 4, 4000L);
    assertEquals(z.statements, zs.statements);
    assertEquals("true", zs.sessionConf.get(sortWithinFiles));
    LayoutConfig ls = emit("delta.liquid.hilbert.sorted", null, 4, 4000L);
    assertEquals(liquid.statements.subList(0, 2), ls.statements.subList(0, 2));
    assertEquals("true", ls.sessionConf.get(sortWithinFiles));
    LayoutConfig pinned =
        Emitters.emit(
            REGISTRY.method("delta.optimize.zorder"),
            new Emitters.Context("db.t", null, Arrays.asList("u", "v"), 4, null, RECORD, 64, 30));
    assertEquals("64", pinned.sessionConf.get("spark.databricks.io.skipping.mdc.rangeId.max"));
    assertEquals(
        "30", pinned.sessionConf.get("spark.sql.execution.rangeExchange.sampleSizePerPartition"));
  }

  @Test
  void asIsAndUnknownEmitters() {
    Emitters.Context ctx =
        new Emitters.Context("t", null, Arrays.asList("u", "v"), 1, null, RECORD);
    LayoutConfig asIs = Emitters.asIs("delta", ctx);
    assertEquals("as_is", asIs.methodId);
    assertTrue(asIs.statements.isEmpty() && asIs.sessionConf.isEmpty());
    Method unknown =
        Method.fromJson(
            (Map<?, ?>)
                Json.parse(
                    "{\"id\": \"x.y\", \"system\": \"x\", \"versions\": \"*\", \"phase\": \"WRITE\","
                        + " \"layout\": \"LINEAR\", \"scope\": \"GLOBAL\", \"emitter\": \"x.none\"}"));
    assertThrows(IllegalArgumentException.class, () -> Emitters.emit(unknown, ctx));
    assertEquals("'a\\'b\\\\c'", Emitters.sqlString("a'b\\c"));
    assertEquals(
        "ALTER TABLE t SET TBLPROPERTIES ('k'='v')",
        Emitters.setProperties("t", Collections.singletonMap("k", "v")));
  }
}
