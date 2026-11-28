package io.github.liuguanli.sfcost.advisor.emit;

import io.github.liuguanli.sfcost.advisor.capability.Method;
import io.github.liuguanli.sfcost.advisor.json.Json;
import io.github.liuguanli.sfcost.advisor.keys.CurveFamily;
import io.github.liuguanli.sfcost.advisor.record.DecisionRecord;
import io.github.liuguanli.sfcost.advisor.writer.Scope;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Builds the {@link LayoutConfig} of a method from its {@code emitter} id. */
public final class Emitters {
  private Emitters() {}

  /** What an emitter needs besides the method. */
  public static final class Context {
    /** Table identifier as used in SQL, e.g. {@code db.t} or {@code cat.db.t}. */
    public final String table;
    /** Iceberg catalog for {@code CALL <catalog>.system...}; may be null. */
    public final String catalog;
    /** Columns in the order the configuration lists them. */
    public final List<String> columns;
    /** Output tasks T. */
    public final int tasks;
    /** Total data bytes of the table, or null if unknown. */
    public final Long tableBytes;
    public final DecisionRecord record;
    /** Range ids per column for Delta's curves ({@code mdc.rangeId.max}). */
    public final int deltaRangeIdMax;
    /** Spark's range-sample size per partition, which Delta uses for its range ids. */
    public final int deltaSampleSizePerPartition;

    public Context(
        String table,
        String catalog,
        List<String> columns,
        int tasks,
        Long tableBytes,
        DecisionRecord record) {
      this(table, catalog, columns, tasks, tableBytes, record, 1000, 100);
    }

    public Context(
        String table,
        String catalog,
        List<String> columns,
        int tasks,
        Long tableBytes,
        DecisionRecord record,
        int deltaRangeIdMax,
        int deltaSampleSizePerPartition) {
      this.table = table;
      this.catalog = catalog;
      this.columns = new ArrayList<>(columns);
      this.tasks = tasks;
      this.tableBytes = tableBytes;
      this.record = record;
      this.deltaRangeIdMax = deltaRangeIdMax;
      this.deltaSampleSizePerPartition = deltaSampleSizePerPartition;
    }
  }

  public static List<String> knownEmitters() {
    List<String> ids = new ArrayList<>();
    ids.add("hudi.bulk_insert");
    ids.add("hudi.clustering");
    ids.add("iceberg.write_order");
    ids.add("iceberg.rewrite");
    ids.add("delta.optimize_zorder");
    ids.add("delta.liquid");
    return ids;
  }

  /** Configuration for keeping the current layout (or writing without a layout step). */
  public static LayoutConfig asIs(String system, Context ctx) {
    List<String> notes = new ArrayList<>();
    notes.add("No layout step is better than the threshold; write or keep the data as is.");
    return new LayoutConfig(
        "as_is",
        system,
        "AS_IS",
        ctx.columns,
        new LinkedHashMap<>(),
        new LinkedHashMap<>(),
        new ArrayList<>(),
        notes);
  }

  public static LayoutConfig emit(Method method, Context ctx) {
    Map<String, String> session = new LinkedHashMap<>();
    Map<String, String> write = new LinkedHashMap<>();
    List<String> statements = new ArrayList<>();
    List<String> notes = new ArrayList<>();
    String cols = String.join(",", ctx.columns);
    switch (method.emitter) {
      case "hudi.bulk_insert":
        hudiBulkInsert(method, ctx, cols, session, write, notes);
        break;
      case "hudi.clustering":
        hudiClustering(method, ctx, cols, session, statements, notes);
        break;
      case "iceberg.write_order":
        icebergWriteOrder(method, ctx, session, write, statements, notes);
        break;
      case "iceberg.rewrite":
        icebergRewrite(method, ctx, session, statements, notes);
        break;
      case "delta.optimize_zorder":
      case "delta.liquid":
        delta(method, ctx, session, statements, notes);
        break;
      default:
        throw new IllegalArgumentException(
            "Unknown emitter '" + method.emitter + "' of method " + method.id);
    }
    return new LayoutConfig(
        method.id, method.system, method.phase.name(), ctx.columns, session, write, statements, notes);
  }

  private static void pinTasks(Map<String, String> session, int tasks) {
    session.put("spark.sql.shuffle.partitions", Integer.toString(tasks));
    session.put("spark.sql.adaptive.coalescePartitions.enabled", "false");
  }

  private static void hudiBulkInsert(
      Method method,
      Context ctx,
      String cols,
      Map<String, String> session,
      Map<String, String> write,
      List<String> notes) {
    write.put("hoodie.datasource.write.operation", "bulk_insert");
    write.put("hoodie.datasource.write.row.writer.enable", "true");
    write.put("hoodie.bulkinsert.shuffle.parallelism", Integer.toString(ctx.tasks));
    if (method.layout.family() == CurveFamily.LINEAR) {
      write.put(
          "hoodie.bulkinsert.user.defined.partitioner.class",
          "org.apache.hudi.execution.bulkinsert.RowCustomColumnsSortPartitioner");
      write.put("hoodie.bulkinsert.user.defined.partitioner.sort.columns", cols);
      // The partitioner sorts with spark.sql.shuffle.partitions ranges, then coalesces to T tasks;
      // pinning both to T keeps every task one contiguous key range.
      pinTasks(session, ctx.tasks);
    } else {
      write.put(
          "hoodie.bulkinsert.user.defined.partitioner.class",
          "org.apache.hudi.execution.bulkinsert.RowSpatialCurveSortPartitioner");
      write.put("hoodie.clustering.plan.strategy.sort.columns", cols);
      write.put(
          "hoodie.layout.optimize.strategy",
          method.layout.family() == CurveFamily.ZORDER ? "z-order" : "hilbert");
      write.put("hoodie.layout.optimize.curve.build.method", "direct");
      notes.add(
          "Hudi orders the curve dimensions by the columns' positions in the written schema;"
              + " the score already uses that order.");
    }
    write.put("hoodie.datasource.write.commitmeta.key.prefix", DecisionRecord.PREFIX);
    write.putAll(ctx.record.properties());
    notes.add("The decision is stored in the commit metadata (extraMetadata) under sfc.layout.*.");
  }

  private static void hudiClustering(
      Method method,
      Context ctx,
      String cols,
      Map<String, String> session,
      List<String> statements,
      List<String> notes) {
    String strategy;
    switch (method.layout.family()) {
      case ZORDER:
        strategy = "z-order";
        break;
      case HILBERT:
        strategy = "hilbert";
        break;
      default:
        strategy = "linear";
        // Linear clustering uses the same sort-then-coalesce partitioner as bulk_insert.
        pinTasks(session, ctx.tasks);
    }
    List<String> options = new ArrayList<>();
    if (ctx.tableBytes != null) {
      long target = hudiClusteringTarget(ctx.tableBytes, ctx.tasks);
      long all = ctx.tableBytes + 1;
      if (ceilDiv(ctx.tableBytes, target) != ctx.tasks) {
        notes.add("tableBytes too small to pin exactly " + ctx.tasks + " output files.");
      }
      notes.add(
          "Hudi plans ceil(tableBytes / target) output files from the base-file sizes on disk and"
              + " rolls a file over at about 1.1 x target bytes; target is the largest value that"
              + " still gives "
              + ctx.tasks
              + " files.");
      options.add("hoodie.clustering.plan.strategy.target.file.max.bytes=" + target);
      options.add("hoodie.clustering.plan.strategy.small.file.limit=" + all);
      options.add("hoodie.clustering.plan.strategy.max.bytes.per.group=" + all);
      options.add("hoodie.clustering.plan.strategy.max.num.groups=1");
    } else {
      notes.add(
          "tableBytes unknown: Hudi picks the number of output files from"
              + " hoodie.clustering.plan.strategy.target.file.max.bytes.");
    }
    StringBuilder sql = new StringBuilder("CALL run_clustering(table => '");
    sql.append(ctx.table).append("', order => '").append(cols);
    sql.append("', order_strategy => '").append(strategy).append('\'');
    if (!options.isEmpty()) {
      sql.append(", options => '").append(String.join(",", options)).append('\'');
    }
    sql.append(')');
    statements.add(sql.toString());
    notes.add("run_clustering cannot attach commit metadata; the decision stays in the operation log.");
  }

  private static void icebergWriteOrder(
      Method method,
      Context ctx,
      Map<String, String> session,
      Map<String, String> write,
      List<String> statements,
      List<String> notes) {
    String order = icebergLinearOrder(ctx.columns);
    switch (method.scope) {
      case GLOBAL:
        statements.add("ALTER TABLE " + ctx.table + " WRITE ORDERED BY " + order);
        pinTasks(session, ctx.tasks);
        // The ordered write is a rebalance; AQE would split a skewed range across tasks, giving
        // files with overlapping keys.
        session.put("spark.sql.adaptive.optimizeSkewsInRebalancePartitions.enabled", "false");
        break;
      case LOCAL:
        statements.add("ALTER TABLE " + ctx.table + " WRITE LOCALLY ORDERED BY " + order);
        // LOCALLY ORDERED BY leaves write.distribution-mode unset, and a sorted table then
        // defaults to a global range shuffle (SparkWriteConf.defaultWriteDistributionMode).
        statements.add(
            "ALTER TABLE " + ctx.table + " SET TBLPROPERTIES ('write.distribution-mode'='none')");
        notes.add("Each write task sorts its own rows; T is the number of input tasks.");
        break;
      default:
        throw new IllegalArgumentException("Unsupported scope for " + method.id);
    }
    statements.add(setProperties(ctx.table, ctx.record.properties()));
    write.putAll(ctx.record.withPrefix("snapshot-property." + DecisionRecord.PREFIX));
  }

  private static void icebergRewrite(
      Method method,
      Context ctx,
      Map<String, String> session,
      List<String> statements,
      List<String> notes) {
    String sortOrder;
    switch (method.layout) {
      case ICEBERG_ZORDER:
        sortOrder = "zorder(" + String.join(",", ctx.columns) + ")";
        break;
      case ICEBERG_HILBERT:
        sortOrder = "hilbert(" + String.join(",", ctx.columns) + ")";
        break;
      default:
        sortOrder = icebergLinearOrder(ctx.columns);
    }
    Map<String, String> options = new LinkedHashMap<>();
    options.put("rewrite-all", "true");
    options.put("min-input-files", "1");
    if (ctx.tableBytes != null) {
      long target = Math.max(1, ctx.tableBytes / ctx.tasks);
      if (ctx.tableBytes / target != ctx.tasks) {
        notes.add("tableBytes too small to pin exactly " + ctx.tasks + " output files.");
      }
      options.put("target-file-size-bytes", Long.toString(target));
      options.put("max-file-group-size-bytes", Long.toString(ctx.tableBytes + 1));
    } else {
      notes.add("tableBytes unknown: Iceberg sizes the output by target-file-size-bytes.");
    }
    StringBuilder map = new StringBuilder("map(");
    boolean first = true;
    for (Map.Entry<String, String> e : options.entrySet()) {
      if (!first) {
        map.append(", ");
      }
      first = false;
      map.append(sqlString(e.getKey())).append(", ").append(sqlString(e.getValue()));
    }
    map.append(')');
    String prefix = ctx.catalog == null || ctx.catalog.isEmpty() ? "" : ctx.catalog + ".";
    statements.add(
        "CALL "
            + prefix
            + "system.rewrite_data_files(table => "
            + sqlString(ctx.table)
            + ", strategy => 'sort', sort_order => "
            + sqlString(sortOrder)
            + ", options => "
            + map
            + ")");
    statements.add(setProperties(qualified(ctx), ctx.record.properties()));
    session.put("spark.sql.adaptive.coalescePartitions.enabled", "false");
  }

  private static void delta(
      Method method,
      Context ctx,
      Map<String, String> session,
      List<String> statements,
      List<String> notes) {
    String cols = String.join(", ", ctx.columns);
    boolean liquid = method.emitter.equals("delta.liquid");
    if (liquid) {
      statements.add("ALTER TABLE " + ctx.table + " CLUSTER BY (" + cols + ")");
      statements.add("OPTIMIZE " + ctx.table + " FULL");
    } else {
      statements.add("OPTIMIZE " + ctx.table + " ZORDER BY (" + cols + ")");
    }
    if (ctx.tableBytes != null) {
      long maxFileSize = Math.max(1, ctx.tableBytes / ctx.tasks);
      if (ctx.tableBytes / maxFileSize != ctx.tasks) {
        notes.add("tableBytes too small to pin exactly " + ctx.tasks + " output files.");
      }
      // OPTIMIZE writes about max(1, binSize / maxFileSize) files per bin.
      session.put("spark.databricks.delta.optimize.maxFileSize", Long.toString(maxFileSize));
      if (liquid) {
        // Liquid OPTIMIZE clusters each bin (ZCube, 150 GB by default) on its own; one bin
        // keeps one key range over the whole table, as the score assumes.
        session.put(
            "spark.databricks.delta.optimize.clustering.mergeStrategy.minCubeSize.targetCubeSize",
            Long.toString(ctx.tableBytes + 1));
      }
    } else {
      notes.add("tableBytes unknown: Delta sizes the output by optimize.maxFileSize.");
      if (liquid) {
        notes.add(
            "Liquid OPTIMIZE clusters each ZCube (150 GB by default) separately; larger tables"
                + " get one key range per ZCube.");
      }
    }
    // The key model computes range ids with these two settings.
    session.put(
        "spark.databricks.io.skipping.mdc.rangeId.max", Integer.toString(ctx.deltaRangeIdMax));
    session.put(
        "spark.sql.execution.rangeExchange.sampleSizePerPartition",
        Integer.toString(ctx.deltaSampleSizePerPartition));
    if (method.scope == Scope.GLOBAL) {
      // Delta 4.0+ can also sort each output file by the curve key, so its row groups hold
      // consecutive key ranges (MultiDimClustering; internal setting, off by default).
      session.put("spark.databricks.io.skipping.mdc.sortWithinFiles", "true");
      notes.add(
          "Uses Delta's internal setting spark.databricks.io.skipping.mdc.sortWithinFiles (4.0+).");
    }
    session.put("spark.databricks.delta.commitInfo.userMetadata", Json.write(ctx.record.properties()));
    statements.add(setProperties(ctx.table, ctx.record.properties()));
  }

  static String icebergLinearOrder(List<String> columns) {
    List<String> parts = new ArrayList<>();
    for (String c : columns) {
      parts.add(c + " ASC NULLS FIRST");
    }
    return String.join(", ", parts);
  }

  private static String qualified(Context ctx) {
    return ctx.catalog == null || ctx.catalog.isEmpty() || ctx.table.startsWith(ctx.catalog + ".")
        ? ctx.table
        : ctx.catalog + "." + ctx.table;
  }

  static String setProperties(String table, Map<String, String> props) {
    List<String> parts = new ArrayList<>();
    for (Map.Entry<String, String> e : props.entrySet()) {
      parts.add(sqlString(e.getKey()) + "=" + sqlString(e.getValue()));
    }
    return "ALTER TABLE " + table + " SET TBLPROPERTIES (" + String.join(", ", parts) + ")";
  }

  static String sqlString(String s) {
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'";
  }

  /**
   * Largest clustering target with {@code ceil(bytes / target) == tasks}: the target is also the
   * file roll-over size, so a larger one leaves more room when the output compresses worse.
   */
  static long hudiClusteringTarget(long bytes, int tasks) {
    if (tasks == 1) {
      return Math.max(1, 2 * bytes);
    }
    return Math.max(1, Math.max(ceilDiv(bytes, tasks), (bytes - 1) / (tasks - 1)));
  }

  private static long ceilDiv(long a, long b) {
    return (a + b - 1) / b;
  }
}
