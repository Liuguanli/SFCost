package io.github.liuguanli.sfcost.advisor.spark;

import io.github.liuguanli.sfcost.advisor.AdvisorRequest;
import io.github.liuguanli.sfcost.advisor.CandidateResult;
import io.github.liuguanli.sfcost.advisor.Decision;
import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import io.github.liuguanli.sfcost.advisor.json.Json;
import io.github.liuguanli.sfcost.advisor.query.Workload;
import io.github.liuguanli.sfcost.advisor.sketch.LayoutModel;
import io.github.liuguanli.sfcost.advisor.writer.UnitLevel;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.Comparator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.stream.Collectors;
import java.util.stream.Stream;
import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.apache.spark.sql.types.StructType;

/**
 * Inputs and results of the engine experiment ({@code tools/eval_engines.py}): the 1M-row NYC and
 * TPC-H samples as four input tasks in sample order, their 400 queries, and one JSON line per
 * measured layout. The experiment classes run only with {@code -Dadvisor.experiment.dir}.
 */
public final class ExperimentSupport {
  /** System property: the experiment directory (inputs under data/, results under results/). */
  public static final String DIR = "advisor.experiment.dir";

  /** System property: comma-separated datasets to run (default {@code nyc,tpch}). */
  public static final String DATASETS = "advisor.experiment.datasets";

  /** System property: Parquet row-group byte target (default {@code 1} for 100-row groups). */
  public static final String RG_BYTES = "advisor.experiment.rgBytes";

  /** System property: optional directory to stage written Parquet files for native SQL timing. */
  public static final String STAGE_DIR = "advisor.experiment.stageDir";

  /** System property: max held-out queries to time natively via Spark Hudi reader (default 24). */
  public static final String SPARK_SQL_LIMIT = "advisor.experiment.sparkSqlQueries";

  /** System property: comma-separated task counts (default {@code 1,4}). */
  public static final String TASKS_PROP = "advisor.experiment.tasks";

  public static final String[] COLUMNS = {"u", "v"};
  public static final int[] TASKS = {1, 4};
  public static final int ROW_GROUP_ROWS = 100;

  /** Configured Parquet row-group target in bytes (1 = 100-row exact test; >1 = real byte cuts). */
  public static long rgBytes() {
    return Long.parseLong(System.getProperty(RG_BYTES, "1"));
  }

  /** Configured writer task counts. */
  public static int[] configuredTasks() {
    String raw = System.getProperty(TASKS_PROP, "");
    if (raw == null || raw.trim().isEmpty()) {
      return TASKS;
    }
    return Arrays.stream(raw.split(","))
        .map(String::trim)
        .filter(s -> !s.isEmpty())
        .mapToInt(Integer::parseInt)
        .toArray();
  }

  /** Short workspace path for Windows MAX_PATH safety when {@code advisor.experiment.workDir} is set. */
  public static Path tableRoot(Path fallback, String engine) {
    String w = System.getProperty("advisor.experiment.workDir", "");
    if (w == null || w.trim().isEmpty()) {
      return fallback;
    }
    try {
      Path p = Paths.get(w).toAbsolutePath().resolve(engine);
      Files.createDirectories(p);
      return p;
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
  }

  /**
   * Row-group row estimate: exact 100 when rgBytes=1; otherwise the median row count of non-trailing
   * row groups read directly from the existing as-is Parquet file footers (since Parquet checks
   * {@code parquet.block.size} against in-memory buffered size rather than compressed file bytes).
   */
  public static int estimateRowsPerRg(List<String> asIsFiles, long totalRows, long tableBytes) {
    long target = rgBytes();
    if (target <= 1L) {
      return ROW_GROUP_ROWS;
    }
    List<Long> nonFinal = new ArrayList<>();
    List<Long> allRgs = new ArrayList<>();
    org.apache.hadoop.conf.Configuration conf = new org.apache.hadoop.conf.Configuration();
    for (String f : asIsFiles) {
      try (org.apache.parquet.hadoop.ParquetFileReader reader =
          org.apache.parquet.hadoop.ParquetFileReader.open(
              org.apache.parquet.hadoop.util.HadoopInputFile.fromPath(
                  new org.apache.hadoop.fs.Path(f), conf))) {
        List<org.apache.parquet.hadoop.metadata.BlockMetaData> blocks =
            reader.getFooter().getBlocks();
        for (int g = 0; g < blocks.size(); g++) {
          long rc = blocks.get(g).getRowCount();
          if (rc > 0) {
            allRgs.add(rc);
            if (g + 1 < blocks.size()) {
              nonFinal.add(rc);
            }
          }
        }
      } catch (IOException e) {
        throw new UncheckedIOException(e);
      }
    }
    List<Long> pool = nonFinal.isEmpty() ? allRgs : nonFinal;
    if (!pool.isEmpty()) {
      Collections.sort(pool);
      return (int) Math.max(100L, pool.get(pool.size() / 2));
    }
    if (tableBytes <= 0L || totalRows <= 0L) {
      return ROW_GROUP_ROWS;
    }
    long est = Math.round((double) totalRows * ((double) target / (double) tableBytes));
    return (int) Math.max(100L, Math.min(Integer.MAX_VALUE / 2, est));
  }

  /**
   * minImprovement of a forced run (a one-method allow list): the method is applied and measured
   * even if it scores worse than as-is, e.g. Delta's OPTIMIZE ZORDER BY without sorted files.
   */
  public static final double FORCE = Double.NEGATIVE_INFINITY;

  private ExperimentSupport() {}

  public static Path dir() {
    String d = System.getProperty(DIR);
    if (d == null || d.isEmpty()) {
      throw new IllegalStateException("set -D" + DIR);
    }
    return Paths.get(d).toAbsolutePath();
  }

  /** The datasets to run, for {@code @MethodSource}. */
  public static Stream<String> datasets() {
    return Arrays.stream(System.getProperty(DATASETS, "nyc,tpch").split(","))
        .map(String::trim)
        .filter(s -> !s.isEmpty());
  }

  /** The dataset's rows as one input task per input file (id, u, v), each in sample order. */
  public static Dataset<Row> input(SparkSession spark, String dataset) {
    spark.conf().set("spark.sql.files.minPartitionNum", "1");
    spark.conf().set("spark.sql.files.maxPartitionBytes", String.valueOf(2L * 1024 * 1024 * 1024));
    List<String> parts;
    try (Stream<Path> s = Files.list(dir().resolve("data").resolve(dataset))) {
      parts =
          s.filter(p -> p.getFileName().toString().startsWith("part-"))
              .sorted()
              .map(Path::toString)
              .collect(Collectors.toList());
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
    Dataset<Row> out = null;
    for (String p : parts) {
      Dataset<Row> d = spark.read().parquet(p);
      out = out == null ? d : out.union(d);
    }
    if (out == null || SparkTestSupport.partitions(out) != parts.size()) {
      throw new IllegalStateException(
          "expected one input task per file of "
              + dataset
              + " (files="
              + parts.size()
              + ", partitions="
              + (out == null ? 0 : SparkTestSupport.partitions(out))
              + ")");
    }
    return out;
  }

  /** The dataset's queries, in file order, and their split. */
  public static final class Queries {
    /** Calibration queries weigh 1 and held-out queries 0: scores and picks see only calibration. */
    public final Workload workload;

    public final List<String> splits;

    Queries(Workload workload, List<String> splits) {
      this.workload = workload;
      this.splits = splits;
    }
  }

  /** {@code u >= u_lo AND u < u_hi AND v >= v_lo AND v < v_hi} for every row of queries.csv. */
  public static Queries queries(String dataset, StructType schema) {
    List<String> lines;
    try {
      lines =
          Files.readAllLines(
              dir().resolve("data").resolve(dataset).resolve("queries.csv"), StandardCharsets.UTF_8);
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
    List<String> header = Arrays.asList(lines.get(0).split(","));
    int split = header.indexOf("split");
    int[] bounds = {
      header.indexOf("u_lo"), header.indexOf("u_hi"), header.indexOf("v_lo"), header.indexOf("v_hi")
    };
    StringBuilder text = new StringBuilder();
    List<String> splits = new ArrayList<>();
    for (String line : lines.subList(1, lines.size())) {
      if (line.isEmpty()) {
        continue;
      }
      String[] f = line.split(",");
      splits.add(f[split]);
      text.append("calibration".equals(f[split]) ? "1" : "0")
          .append(" | u >= ")
          .append(f[bounds[0]])
          .append(" AND u < ")
          .append(f[bounds[1]])
          .append(" AND v >= ")
          .append(f[bounds[2]])
          .append(" AND v < ")
          .append(f[bounds[3]])
          .append('\n');
    }
    ColumnType[] types = SparkLayoutAdvisor.columnTypes(schema, COLUMNS);
    Workload workload = Workload.parseText(text.toString(), COLUMNS, types);
    if (workload.queries().size() != splits.size()) {
      throw new IllegalStateException("parsed " + workload.queries().size() + " queries");
    }
    return new Queries(workload, Collections.unmodifiableList(splits));
  }

  /** Request over (u, v) with the dataset's workload for {@code hudi}, {@code iceberg} or {@code delta}. */
  public static AdvisorRequest.Builder request(String system, StructType schema, Queries queries) {
    AdvisorRequest.Builder b =
        AdvisorRequest.builder()
            .system(system, SparkTestSupport.engineVersion(system))
            .sparkVersion(SparkTestSupport.SPARK_VERSION)
            .workload(queries.workload);
    if (system.equals("hudi")) {
      b.hudi(SparkLayoutAdvisor.hudiSchemaPositions(schema, COLUMNS[0], COLUMNS[1]));
    }
    return b;
  }

  public static long millisSince(long nanos) {
    return (System.nanoTime() - nanos) / 1_000_000;
  }

  /**
   * Advise time by phase, in ms, from the operation log's timestamps: the first scan (domain and
   * sample), planning (key models and blocks), the second scan (per-block boxes) and scoring.
   */
  public static Map<String, Object> phases(List<String> lines) {
    Instant input = null;
    Instant domain = null;
    Instant planned = null;
    Instant merged = null;
    Instant scored = null;
    for (String line : lines) {
      Map<?, ?> e = (Map<?, ?>) Json.parse(line);
      Instant ts = Instant.parse((String) e.get("ts"));
      switch ((String) e.get("event")) {
        case "input":
          input = ts;
          break;
        case "plan.domain":
          domain = domain == null ? ts : domain;
          planned = ts;
          break;
        case "plan.model":
        case "plan.candidates":
          planned = merged == null ? ts : planned;
          break;
        case "sketch.merge":
          merged = ts;
          break;
        case "emit":
          scored = scored == null ? ts : scored;
          break;
        default:
      }
    }
    Map<String, Object> out = new LinkedHashMap<>();
    out.put("scan1", between(input, domain));
    out.put("plan", between(domain, planned));
    out.put("scan2", between(planned, merged));
    out.put("score", between(merged, scored));
    return out;
  }

  private static Long between(Instant a, Instant b) {
    return a == null || b == null ? null : Duration.between(a, b).toMillis();
  }

  /** {@code adviseMs} and {@code advisePhasesMs} of one advise call, for {@link #measured}. */
  public static Map<String, Object> adviseExtra(long adviseMillis, List<String> log) {
    Map<String, Object> out = new LinkedHashMap<>();
    out.put("adviseMs", adviseMillis);
    out.put("advisePhasesMs", phases(log));
    return out;
  }

  /** AQE is on by default in Spark; layouts are applied with it on, as-is tables written without. */
  public static void adaptive(SparkSession spark, boolean on) {
    spark.conf().set("spark.sql.adaptive.enabled", Boolean.toString(on));
  }

  /**
   * One measured layout: the candidate's per-query prediction {@code V_q} against the units a
   * min/max reader keeps in the files the engine wrote ({@code A_q}).
   */
  public static Map<String, Object> measured(
      String engine,
      String dataset,
      AdvisorRequest request,
      CandidateResult c,
      LayoutModel model,
      List<ParquetUnits> files,
      Map<String, Object> extra) {
    UnitLevel level = c.writer.level;
    long[] actual = LayoutChecks.kept(request.workload, files, level);
    long[] wideBytes = LayoutChecks.keptBytes(request.workload, files, level, false);
    long[] narrowBytes = LayoutChecks.keptBytes(request.workload, files, level, true);
    int nonEmpty = 0;
    int unsorted = 0;
    // Row groups other than a file's last that do not hold exactly rowsPerRowGroup rows.
    int irregular = 0;
    long rows = 0;
    long totalFileBytes = 0;
    List<Integer> rgSizes = new ArrayList<>();
    for (ParquetUnits f : files) {
      totalFileBytes += f.fileBytes;
      if (f.rows.size() > 0) {
        nonEmpty++;
        rows += f.rows.size();
        if (model != null && LayoutChecks.firstDescent(model, f.rows) >= 0) {
          unsorted++;
        }
      }
      for (int g = 0; g < f.rowGroups(); g++) {
        int rgLen = f.rowGroupEnds[g] - f.rowGroupStart(g);
        rgSizes.add(rgLen);
        if (g + 1 < f.rowGroups() && rgLen != c.writer.rowsPerRowGroup) {
          irregular++;
        }
      }
    }
    Collections.sort(rgSizes);
    int violations = 0;
    long maxUnderUnits = 0;
    double maxActOverV = 1.0;
    for (int q = 0; q < actual.length; q++) {
      if (actual[q] > c.v[q]) {
        violations++;
        long diff = actual[q] - c.v[q];
        if (diff > maxUnderUnits) {
          maxUnderUnits = diff;
        }
        double ratio = (double) actual[q] / Math.max(1.0, (double) c.v[q]);
        if (ratio > maxActOverV) {
          maxActOverV = ratio;
        }
      }
    }
    long totalFiles = Math.max(1L, LayoutChecks.units(files, UnitLevel.FILE));
    long totalRgs = Math.max(1L, LayoutChecks.units(files, UnitLevel.ROW_GROUP));
    long[] keptFiles = LayoutChecks.kept(request.workload, files, UnitLevel.FILE);
    long[] keptRgs = LayoutChecks.kept(request.workload, files, UnitLevel.ROW_GROUP);
    double sumKeptFiles = 0.0;
    double sumKeptRgs = 0.0;
    for (int q = 0; q < actual.length; q++) {
      sumKeptFiles += keptFiles[q];
      sumKeptRgs += keptRgs[q];
    }
    double meanFileSkipPct =
        actual.length == 0 ? 0.0 : 100.0 * (1.0 - (sumKeptFiles / actual.length) / totalFiles);
    double meanRgSkipPct =
        actual.length == 0 ? 0.0 : 100.0 * (1.0 - (sumKeptRgs / actual.length) / totalRgs);
    Map<String, Object> r = header(engine, dataset, "layout");
    r.put("candidate", c.id);
    r.put("method", c.methodId);
    r.put("phase", c.phase);
    r.put("layout", c.kind);
    r.put("scope", c.scope);
    r.put("columns", c.columns);
    r.put("tasks", c.writer.tasks);
    r.put("level", level);
    r.put("rgBytesTarget", rgBytes());
    r.put("rowsPerRowGroup", c.writer.rowsPerRowGroup);
    r.put("guarantee", c.guarantee);
    r.put("keyOrderExact", c.keyOrderExact);
    r.put("unitsExact", c.unitsExact);
    r.put("blocksExact", c.blocksExact);
    r.put("notes", c.notes);
    r.put("rows", rows);
    r.put("files", nonEmpty);
    r.put("tableBytes", totalFileBytes);
    r.put("rgRowsMin", rgSizes.isEmpty() ? 0 : rgSizes.get(0));
    r.put("rgRowsMedian", rgSizes.isEmpty() ? 0 : rgSizes.get(rgSizes.size() / 2));
    r.put("rgRowsMax", rgSizes.isEmpty() ? 0 : rgSizes.get(rgSizes.size() - 1));
    r.put("irregularRowGroups", irregular);
    r.put("unsortedFiles", model == null ? null : unsorted);
    r.put("overlap", model == null ? null : LayoutChecks.overlap(model, files));
    r.put("predictedUnits", c.units);
    r.put("actualUnits", LayoutChecks.units(files, level));
    r.put("totalDataFiles", LayoutChecks.units(files, UnitLevel.FILE));
    r.put("totalRowGroups", LayoutChecks.units(files, UnitLevel.ROW_GROUP));
    r.put("meanFileSkipPct", Math.round(meanFileSkipPct * 100.0) / 100.0);
    r.put("meanRgSkipPct", Math.round(meanRgSkipPct * 100.0) / 100.0);
    r.put("score", c.score);
    r.put("violations", violations);
    r.put(
        "violationPct",
        actual.length == 0 ? 0.0 : Math.round((10000.0 * violations) / actual.length) / 100.0);
    r.put("maxUnderestimateUnits", maxUnderUnits);
    r.put("maxActualOverVRatio", Math.round(maxActOverV * 1000.0) / 1000.0);
    r.put("predictedV", list(c.v));
    r.put("actualA", list(actual));
    r.put("actualWideBytes", list(wideBytes));
    r.put("actualNarrowBytes", list(narrowBytes));
    String staged = stageWrittenFiles(engine, dataset, c, files);
    if (staged != null) {
      r.put("stagedDir", staged);
    }
    r.putAll(extra);
    return r;
  }

  /**
   * Executes up to {@code advisor.experiment.sparkSqlQueries} held-out range queries natively
   * through Spark (e.g., {@code spark.read().format("hudi").load(path)}) and returns their QIDs and
   * wall-clock latencies in milliseconds (microseconds rounded to 2 decimals).
   */
  public static Map<String, Object> timeNativeSparkQueries(Dataset<Row> readerDf, String dataset) {
    int limit = Integer.parseInt(System.getProperty(SPARK_SQL_LIMIT, "24"));
    Map<String, Object> out = new LinkedHashMap<>();
    if (limit <= 0) {
      return out;
    }
    List<String> lines;
    try {
      lines =
          Files.readAllLines(
              dir().resolve("data").resolve(dataset).resolve("queries.csv"), StandardCharsets.UTF_8);
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
    List<String> header = Arrays.asList(lines.get(0).split(","));
    int iQid = header.indexOf("qid");
    int iSplit = header.indexOf("split");
    int iUlo = header.indexOf("u_lo");
    int iUhi = header.indexOf("u_hi");
    int iVlo = header.indexOf("v_lo");
    int iVhi = header.indexOf("v_hi");
    String aggCol = "nyc".equals(dataset) ? "Total_Amt" : "l_extendedprice";
    boolean hasAgg = Arrays.asList(readerDf.columns()).contains(aggCol);

    // Warm up Spark reader & metadata path on the first calibration query
    for (String line : lines.subList(1, lines.size())) {
      if (line.isEmpty()) {
        continue;
      }
      String[] f = line.split(",");
      if ("calibration".equals(f[iSplit])) {
        String pred =
            "u >= " + f[iUlo] + " AND u < " + f[iUhi] + " AND v >= " + f[iVlo] + " AND v < " + f[iVhi];
        Dataset<Row> filtered = readerDf.filter(pred);
        if (hasAgg) {
          filtered
              .agg(
                  org.apache.spark.sql.functions.count("*"),
                  org.apache.spark.sql.functions.sum(aggCol))
              .collect();
        } else {
          filtered.count();
        }
        break;
      }
    }

    List<Integer> qids = new ArrayList<>();
    List<Double> msList = new ArrayList<>();
    for (String line : lines.subList(1, lines.size())) {
      if (line.isEmpty() || qids.size() >= limit) {
        continue;
      }
      String[] f = line.split(",");
      if (!"heldout".equals(f[iSplit])) {
        continue;
      }
      String pred =
          "u >= " + f[iUlo] + " AND u < " + f[iUhi] + " AND v >= " + f[iVlo] + " AND v < " + f[iVhi];
      long t0 = System.nanoTime();
      Dataset<Row> filtered = readerDf.filter(pred);
      if (hasAgg) {
        filtered
            .agg(
                org.apache.spark.sql.functions.count("*"),
                org.apache.spark.sql.functions.sum(aggCol))
            .collect();
      } else {
        filtered.count();
      }
      double elapsedMs = Math.round(((System.nanoTime() - t0) / 1_000_000.0) * 100.0) / 100.0;
      qids.add(Integer.parseInt(f[iQid]));
      msList.add(elapsedMs);
    }
    out.put("sparkNativeQids", qids);
    out.put("sparkNativeMs", msList);
    return out;
  }

  private static String stageWrittenFiles(
      String engine, String dataset, CandidateResult c, List<ParquetUnits> files) {
    String root = System.getProperty(STAGE_DIR, "");
    if (root == null || root.trim().isEmpty() || files.isEmpty()) {
      return null;
    }
    String tag =
        (c.methodId == null ? "as_is" : c.methodId.replace('.', '_')) + "_T" + c.writer.tasks;
    Path dstDir = Paths.get(root).toAbsolutePath().resolve(engine).resolve(dataset).resolve(tag);
    org.apache.hadoop.conf.Configuration conf = new org.apache.hadoop.conf.Configuration();
    try {
      Files.createDirectories(dstDir);
      int idx = 0;
      for (ParquetUnits f : files) {
        if (f.rows.size() == 0) {
          continue;
        }
        org.apache.hadoop.fs.Path hp = new org.apache.hadoop.fs.Path(f.path);
        org.apache.hadoop.fs.FileSystem fs = hp.getFileSystem(conf);
        Path out = dstDir.resolve(String.format("part-%05d.parquet", idx++));
        try (java.io.InputStream in = fs.open(hp)) {
          Files.copy(in, out, java.nio.file.StandardCopyOption.REPLACE_EXISTING);
        }
      }
      return idx > 0 ? dstDir.toString() : null;
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
  }

  /** A decision over all candidates: each one's calibration score and {@code V_q}, and the pick. */
  public static Map<String, Object> selection(
      String engine,
      String dataset,
      AdvisorRequest request,
      Decision d,
      long adviseMillis,
      List<String> log) {
    Map<String, Object> r = header(engine, dataset, "selection");
    r.put("tasks", request.writer.tasks);
    r.put("phase", request.phase);
    r.put("minImprovement", request.minImprovement);
    r.put("chosen", d.chosen.id);
    r.put("chosenMethod", d.chosen.methodId);
    r.put("reason", d.reason);
    r.put("adviseMs", adviseMillis);
    r.put("advisePhasesMs", phases(log));
    r.put("stats", d.stats);
    List<Object> ranked = new ArrayList<>();
    for (CandidateResult c : d.ranked) {
      Map<String, Object> e = new LinkedHashMap<>();
      e.put("candidate", c.id);
      e.put("method", c.methodId);
      e.put("columns", c.columns);
      e.put("score", c.score);
      e.put("units", c.units);
      e.put("guarantee", c.guarantee);
      e.put("predictedV", list(c.v));
      ranked.add(e);
    }
    r.put("ranked", ranked);
    return r;
  }

  private static Map<String, Object> header(String engine, String dataset, String kind) {
    Map<String, Object> r = new LinkedHashMap<>();
    r.put("engine", engine);
    r.put("engineVersion", SparkTestSupport.engineVersion(engine));
    r.put("spark", SparkTestSupport.SPARK_VERSION);
    r.put("dataset", dataset);
    r.put("kind", kind);
    return r;
  }

  /** Appends one JSON line to {@code results/<engine>.jsonl} under the experiment directory. */
  public static void write(String engine, Map<String, Object> record) {
    Path out = dir().resolve("results").resolve(engine + ".jsonl");
    try {
      Files.createDirectories(out.getParent());
      Files.write(
          out,
          Collections.singletonList(Json.write(record)),
          StandardCharsets.UTF_8,
          StandardOpenOption.CREATE,
          StandardOpenOption.APPEND);
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
    StringBuilder line = new StringBuilder("experiment");
    for (String k :
        new String[] {
          "engine", "dataset", "kind", "candidate", "chosen", "tasks", "guarantee", "files",
          "irregularRowGroups", "predictedUnits", "actualUnits", "violations", "adviseMs",
          "applyMs"
        }) {
      if (record.containsKey(k)) {
        line.append(' ').append(k).append('=').append(record.get(k));
      }
    }
    System.out.println(line);
  }

  /** Deletes a local directory tree, given as a path or a {@code file:} URI (best-effort on Windows). */
  public static void delete(String dir) {
    String norm = dir;
    if (norm.length() >= 3
        && norm.charAt(0) == '/'
        && Character.isLetter(norm.charAt(1))
        && norm.charAt(2) == ':') {
      norm = norm.substring(1);
    }
    Path root = norm.startsWith("file:") ? Paths.get(java.net.URI.create(norm)) : Paths.get(norm);
    if (!Files.exists(root)) {
      return;
    }
    try (Stream<Path> s = Files.walk(root)) {
      for (Path p : s.sorted(Comparator.reverseOrder()).collect(Collectors.toList())) {
        try {
          Files.deleteIfExists(p);
        } catch (IOException ignored) {
          p.toFile().deleteOnExit();
        }
      }
    } catch (IOException ignored) {
      // Best-effort cleanup on Windows when OS file scanner briefly holds a handle.
    }
  }

  private static List<Long> list(long[] values) {
    List<Long> out = new ArrayList<>(values.length);
    for (long x : values) {
      out.add(x);
    }
    return out;
  }
}
