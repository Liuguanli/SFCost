package io.github.liuguanli.sfcost.advisor.spark;

import io.github.liuguanli.sfcost.advisor.AdviceSession;
import io.github.liuguanli.sfcost.advisor.AdvisorRequest;
import io.github.liuguanli.sfcost.advisor.Decision;
import io.github.liuguanli.sfcost.advisor.LayoutAdvisor;
import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import io.github.liuguanli.sfcost.advisor.emit.LayoutConfig;
import io.github.liuguanli.sfcost.advisor.log.OperationLog;
import io.github.liuguanli.sfcost.advisor.sketch.DomainStats;
import io.github.liuguanli.sfcost.advisor.sketch.SketchPlan;
import io.github.liuguanli.sfcost.advisor.sketch.TaskSketch;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import org.apache.spark.api.java.JavaRDD;
import org.apache.spark.api.java.JavaSparkContext;
import org.apache.spark.broadcast.Broadcast;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.RuntimeConfig;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.catalyst.InternalRow;
import org.apache.spark.sql.functions;
import org.apache.spark.sql.types.DataType;
import org.apache.spark.sql.types.DataTypes;
import org.apache.spark.sql.types.StructField;
import org.apache.spark.sql.types.StructType;

/**
 * Runs the layout advisor on a Spark {@link Dataset}; nothing in Spark or the table format changes.
 * The Dataset's partitions are the input tasks. Pass 1 builds a {@link DomainStats} per partition
 * and the driver plans; pass 2 builds a {@link TaskSketch} per partition and the driver scores the
 * candidates and decides. Each task sends one bounded summary to the driver; summaries travel as
 * Java-serialized bytes, so any {@code spark.serializer} setting works.
 *
 * <p>Both passes run the Dataset's own physical plan, so persist it if it is expensive or not
 * deterministic. In {@link #advise} the as-is and locally sorted candidates are evaluated on these
 * partitions and assume the engine writes the same partitions; in {@link #adviseTable} the as-is
 * candidate is the table's existing files.
 */
public final class SparkLayoutAdvisor {
  /** Hudi meta columns; {@link #hudiSchemaPositions} skips them. */
  public static final List<String> HUDI_META_COLUMNS =
      Collections.unmodifiableList(
          Arrays.asList(
              "_hoodie_commit_time",
              "_hoodie_commit_seqno",
              "_hoodie_record_key",
              "_hoodie_partition_path",
              "_hoodie_file_name",
              "_hoodie_operation"));

  private SparkLayoutAdvisor() {}

  /** Advisor type of a Spark column type: int, bigint, float or double. */
  public static ColumnType columnType(DataType type) {
    if (DataTypes.IntegerType.equals(type)) {
      return ColumnType.INT;
    }
    if (DataTypes.LongType.equals(type)) {
      return ColumnType.LONG;
    }
    if (DataTypes.FloatType.equals(type)) {
      return ColumnType.FLOAT;
    }
    if (DataTypes.DoubleType.equals(type)) {
      return ColumnType.DOUBLE;
    }
    throw new IllegalArgumentException(
        "Unsupported layout column type "
            + type.simpleString()
            + ": the advisor models int, bigint, float and double columns (the engines key"
            + " tinyint, smallint, decimal, date and timestamp columns differently)");
  }

  /** Advisor types of top-level columns, for building the request's workload. */
  public static ColumnType[] columnTypes(StructType schema, String... columns) {
    ColumnType[] types = new ColumnType[columns.length];
    for (int i = 0; i < columns.length; i++) {
      types[i] = columnType(schema.fields()[fieldIndex(schema, columns[i])].dataType());
    }
    return types;
  }

  /**
   * 0-based positions of two columns among the data columns, the input of {@code
   * AdvisorRequest.Builder.hudi}; Hudi meta columns in the schema are skipped.
   */
  public static int[] hudiSchemaPositions(StructType schema, String first, String second) {
    List<String> data = new ArrayList<>();
    for (StructField f : schema.fields()) {
      if (!HUDI_META_COLUMNS.contains(f.name())) {
        data.add(f.name());
      }
    }
    int[] positions = {data.indexOf(first), data.indexOf(second)};
    for (int i = 0; i < 2; i++) {
      if (positions[i] < 0) {
        throw new IllegalArgumentException(
            "Column '" + (i == 0 ? first : second) + "' not found among " + data);
      }
    }
    return positions;
  }

  /** Opens a session, advises and closes the session; see {@link #advise(Dataset, AdviceSession)}. */
  public static Decision advise(Dataset<Row> data, AdvisorRequest request, OperationLog log) {
    try (AdviceSession session = LayoutAdvisor.open(request, log)) {
      return advise(data, session);
    }
  }

  /**
   * Advises a write of {@code data}: runs both passes over the Dataset's partitions and decides.
   * The as-is candidate is a write of these partitions, each task's rows in arrival order.
   */
  public static Decision advise(Dataset<Row> data, AdviceSession session) {
    return run(data, session, false);
  }

  /**
   * Opens a session, advises a table and closes the session; see {@link #adviseTable(Dataset,
   * AdviceSession)}.
   */
  public static Decision adviseTable(Dataset<Row> table, AdvisorRequest request, OperationLog log) {
    try (AdviceSession session = LayoutAdvisor.open(request, log)) {
      return adviseTable(table, session);
    }
  }

  /**
   * Advises maintenance (clustering, OPTIMIZE, rewrite) of a table's existing files. The as-is
   * candidate is the current files, found with {@code input_file_name()}: at FILE level each file
   * is one unit with the exact box of its rows, however Spark packs small files into one scan task
   * or splits a large file over several. Pass an unfiltered scan of the table as the engine reads
   * it, e.g. {@code spark.table("db.t")} or {@code spark.read().format("delta").load(path)}. The
   * job fails if the scan does not report its input files.
   */
  public static Decision adviseTable(Dataset<Row> table, AdviceSession session) {
    return run(table, session, true);
  }

  private static Decision run(Dataset<Row> data, AdviceSession session, boolean byFile) {
    AdvisorRequest request = session.request();
    StructType schema = data.schema();
    ColumnType ta =
        checkedType(schema.fields()[fieldIndex(schema, request.column(0))], request.type(0));
    ColumnType tb =
        checkedType(schema.fields()[fieldIndex(schema, request.column(1))], request.type(1));
    if (byFile) {
      data =
          data.select(
              data.col(quoted(request.column(0))),
              data.col(quoted(request.column(1))),
              functions.input_file_name(),
              functions.input_file_block_start());
      schema = data.schema();
    }
    int ia = fieldIndex(schema, request.column(0));
    int ib = fieldIndex(schema, request.column(1));
    int sampleSize = request.sampleSize;
    long seed = request.seed;
    SparkSession spark = data.sparkSession();
    JavaRDD<InternalRow> rows = data.queryExecution().toRdd().toJavaRDD();
    session
        .log()
        .event(
            "input",
            "source", "spark",
            "sparkVersion", spark.version(),
            "partitions", rows.getNumPartitions(),
            "asIs", byFile ? "existing files" : "write of the input tasks");

    JavaRDD<byte[]> pass1 =
        rows.mapPartitionsWithIndex(
            (task, it) -> {
              DomainStats stats = new DomainStats(ta, tb, sampleSize, seed);
              long index = 0;
              while (it.hasNext()) {
                InternalRow row = it.next();
                boolean aNull = row.isNullAt(ia);
                boolean bNull = row.isNullAt(ib);
                stats.add(
                    task,
                    index++,
                    aNull ? 0 : payload(row, ia, ta),
                    aNull,
                    bNull ? 0 : payload(row, ib, tb),
                    bNull);
              }
              return Collections.singletonList(JavaBytes.write(stats.trim())).iterator();
            },
            false);
    byte[] domain =
        pass1.treeAggregate(
            JavaBytes.EMPTY, SparkLayoutAdvisor::mergeDomain, SparkLayoutAdvisor::mergeDomain);
    SketchPlan plan =
        session.plan(
            domain.length == 0
                ? session.newDomainStats()
                : JavaBytes.read(domain, DomainStats.class));

    Broadcast<byte[]> shared =
        JavaSparkContext.fromSparkContext(spark.sparkContext()).broadcast(JavaBytes.write(plan));
    try {
      JavaRDD<byte[]> pass2 =
          rows.mapPartitionsWithIndex(
              (task, it) -> {
                TaskSketch sketch = JavaBytes.read(shared.value(), SketchPlan.class).newTaskSketch();
                String file = null;
                long start = -1;
                while (it.hasNext()) {
                  InternalRow row = it.next();
                  if (byFile) {
                    String f = row.isNullAt(2) ? "" : row.getUTF8String(2).toString();
                    long s = row.getLong(3);
                    if (!f.equals(file) || s != start) {
                      if (f.isEmpty()) {
                        throw new IllegalStateException(
                            "adviseTable: the scan of task "
                                + task
                                + " does not report input_file_name(); pass a file scan of the"
                                + " table without shuffles, or use advise()");
                      }
                      sketch.startFile(f);
                      file = f;
                      start = s;
                    }
                  }
                  boolean aNull = row.isNullAt(ia);
                  boolean bNull = row.isNullAt(ib);
                  sketch.add(
                      aNull ? 0 : payload(row, ia, ta),
                      aNull,
                      bNull ? 0 : payload(row, ib, tb),
                      bNull);
                }
                return Collections.singletonList(JavaBytes.write(sketch.finish())).iterator();
              },
              false);
      byte[] merged =
          pass2.treeAggregate(
              JavaBytes.EMPTY, SparkLayoutAdvisor::mergeSketch, SparkLayoutAdvisor::mergeSketch);
      return session.decide(
          merged.length == 0
              ? plan.newTaskSketch().finish()
              : JavaBytes.read(merged, TaskSketch.class));
    } finally {
      shared.destroy();
    }
  }

  private static byte[] mergeDomain(byte[] x, byte[] y) {
    if (x.length == 0 || y.length == 0) {
      return x.length == 0 ? y : x;
    }
    DomainStats merged = JavaBytes.read(x, DomainStats.class);
    return JavaBytes.write(merged.merge(JavaBytes.read(y, DomainStats.class)).trim());
  }

  private static byte[] mergeSketch(byte[] x, byte[] y) {
    if (x.length == 0 || y.length == 0) {
      return x.length == 0 ? y : x;
    }
    TaskSketch merged = JavaBytes.read(x, TaskSketch.class);
    return JavaBytes.write(merged.merge(JavaBytes.read(y, TaskSketch.class)));
  }

  /**
   * Applies a decision: sets its Spark session settings, then runs its statements in order, and
   * logs the outcome. For a WRITE-phase decision, keep the handle open during the write and pass
   * {@link Applied#writeOptions()} to the writer. Closing the handle restores the settings; on
   * failure they are restored before the exception propagates.
   */
  public static Applied apply(SparkSession spark, AdviceSession session, Decision decision) {
    LayoutConfig config = decision.config;
    RuntimeConfig conf = spark.conf();
    Map<String, String> previous = new LinkedHashMap<>();
    List<Object> results = new ArrayList<>();
    try {
      for (Map.Entry<String, String> e : config.sessionConf.entrySet()) {
        String key = e.getKey();
        if (!previous.containsKey(key)) {
          // null: not set on this session, so closing unsets it again.
          previous.put(key, conf.contains(key) ? conf.get(key) : null);
        }
        conf.set(key, e.getValue());
      }
      for (String statement : config.statements) {
        List<String> out = new ArrayList<>();
        for (Row r : spark.sql(statement).takeAsList(10)) {
          out.add(r.toString());
        }
        Map<String, Object> result = new LinkedHashMap<>();
        result.put("statement", statement);
        result.put("rows", out);
        results.add(result);
      }
    } catch (Exception e) {
      restore(conf, previous);
      Map<String, Object> details = details(config, results);
      details.put("error", e.toString());
      session.recordApplied(decision, false, details);
      throw e;
    }
    session.recordApplied(decision, true, details(config, results));
    return new Applied(conf, previous, config.writeOptions);
  }

  /** Session settings applied by {@link #apply}; closing restores them. */
  public static final class Applied implements AutoCloseable {
    private final RuntimeConfig conf;
    private final Map<String, String> previous;
    private final Map<String, String> writeOptions;
    private boolean closed;

    private Applied(
        RuntimeConfig conf, Map<String, String> previous, Map<String, String> writeOptions) {
      this.conf = conf;
      this.previous = previous;
      this.writeOptions = writeOptions;
    }

    /** DataFrame writer options of a WRITE-phase decision (empty otherwise). */
    public Map<String, String> writeOptions() {
      return writeOptions;
    }

    @Override
    public void close() {
      if (!closed) {
        restore(conf, previous);
        closed = true;
      }
    }
  }

  private static Map<String, Object> details(LayoutConfig config, List<Object> results) {
    Map<String, Object> d = new LinkedHashMap<>();
    d.put("phase", config.phase);
    d.put("sessionConf", new ArrayList<>(config.sessionConf.keySet()));
    d.put("statements", results);
    d.put("writeOptions", new ArrayList<>(config.writeOptions.keySet()));
    return d;
  }

  private static void restore(RuntimeConfig conf, Map<String, String> previous) {
    for (Map.Entry<String, String> e : previous.entrySet()) {
      if (e.getValue() == null) {
        conf.unset(e.getKey());
      } else {
        conf.set(e.getKey(), e.getValue());
      }
    }
  }

  /** Payload of a non-null value ({@link ColumnType}); floats widen to double as Hudi does. */
  static long payload(InternalRow row, int ordinal, ColumnType type) {
    switch (type) {
      case INT:
        return row.getInt(ordinal);
      case LONG:
        return row.getLong(ordinal);
      case FLOAT:
        return Double.doubleToRawLongBits(row.getFloat(ordinal));
      default:
        return Double.doubleToRawLongBits(row.getDouble(ordinal));
    }
  }

  /** Top-level column by exact name: the engines match sort columns case-sensitively. */
  static int fieldIndex(StructType schema, String name) {
    String[] names = schema.fieldNames();
    for (int i = 0; i < names.length; i++) {
      if (names[i].equals(name)) {
        return i;
      }
    }
    for (String n : names) {
      if (n.equalsIgnoreCase(name)) {
        throw new IllegalArgumentException(
            "Column '" + name + "' not found; use the exact name '" + n + "'");
      }
    }
    throw new IllegalArgumentException(
        "Column '" + name + "' not found among top-level columns " + Arrays.toString(names));
  }

  /** A top-level column name as a Spark column reference, even if it contains dots. */
  private static String quoted(String name) {
    return "`" + name.replace("`", "``") + "`";
  }

  private static ColumnType checkedType(StructField field, ColumnType declared) {
    ColumnType actual = columnType(field.dataType());
    if (actual != declared) {
      throw new IllegalArgumentException(
          "Column '"
              + field.name()
              + "' is "
              + field.dataType().simpleString()
              + " but the request declares "
              + declared);
    }
    return actual;
  }
}
