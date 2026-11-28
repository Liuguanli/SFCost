package io.github.liuguanli.sfcost.advisor.spark;

import io.github.liuguanli.sfcost.advisor.AdvisorRequest;
import io.github.liuguanli.sfcost.advisor.CandidateResult;
import io.github.liuguanli.sfcost.advisor.Decision;
import io.github.liuguanli.sfcost.advisor.data.ColumnBox;
import io.github.liuguanli.sfcost.advisor.data.Rows;
import io.github.liuguanli.sfcost.advisor.json.Json;
import io.github.liuguanli.sfcost.advisor.keys.Bits;
import io.github.liuguanli.sfcost.advisor.query.Query;
import io.github.liuguanli.sfcost.advisor.query.Workload;
import io.github.liuguanli.sfcost.advisor.score.Refutation;
import io.github.liuguanli.sfcost.advisor.sketch.LayoutModel;
import io.github.liuguanli.sfcost.advisor.writer.UnitLevel;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/** Checks the files an engine wrote against the advisor's key model and score. */
public final class LayoutChecks {
  private LayoutChecks() {}

  /** Index of the first row whose key is below its predecessor's, or -1 if the rows are sorted. */
  public static int firstDescent(LayoutModel model, Rows rows) {
    long[] prev = new long[3];
    long[] cur = new long[3];
    for (int i = 0; i < rows.size(); i++) {
      model.key(rows.a(i), rows.aNull(i), rows.b(i), rows.bNull(i), cur);
      if (i > 0 && Bits.compare(cur, prev) < 0) {
        return i;
      }
      long[] t = prev;
      prev = cur;
      cur = t;
    }
    return -1;
  }

  /**
   * Null if the non-empty files, ordered by their smallest key, hold consecutive key ranges (the
   * largest key of each file is at most the smallest key of the next); otherwise the first overlap.
   */
  public static String overlap(LayoutModel model, List<ParquetUnits> files) {
    List<long[][]> ranges = new ArrayList<>();
    List<String> names = new ArrayList<>();
    for (ParquetUnits f : files) {
      if (f.rows.size() == 0) {
        continue;
      }
      long[] min = null;
      long[] max = null;
      long[] k = new long[3];
      for (int i = 0; i < f.rows.size(); i++) {
        model.key(f.rows.a(i), f.rows.aNull(i), f.rows.b(i), f.rows.bNull(i), k);
        if (min == null || Bits.compare(k, min) < 0) {
          min = k.clone();
        }
        if (max == null || Bits.compare(k, max) > 0) {
          max = k.clone();
        }
      }
      ranges.add(new long[][] {min, max});
      names.add(f.path);
    }
    List<Integer> order = new ArrayList<>();
    for (int i = 0; i < ranges.size(); i++) {
      order.add(i);
    }
    order.sort(
        (x, y) -> {
          int c = Bits.compare(ranges.get(x)[0], ranges.get(y)[0]);
          return c != 0 ? c : Bits.compare(ranges.get(x)[1], ranges.get(y)[1]);
        });
    for (int i = 0; i + 1 < order.size(); i++) {
      long[][] here = ranges.get(order.get(i));
      long[][] next = ranges.get(order.get(i + 1));
      if (Bits.compare(here[1], next[0]) > 0) {
        return names.get(order.get(i)) + " overlaps " + names.get(order.get(i + 1));
      }
    }
    return null;
  }

  /** Number of pruning units: files, or row groups across all files. */
  public static int units(List<ParquetUnits> files, UnitLevel level) {
    int n = 0;
    for (ParquetUnits f : files) {
      if (f.rows.size() > 0) {
        n += level == UnitLevel.FILE ? 1 : f.rowGroups();
      }
    }
    return n;
  }

  /**
   * Per query, the units a min/max reader keeps ({@code A_q}), from the actual rows of each unit
   * under the advisor's refutation rules.
   */
  public static long[] kept(Workload workload, List<ParquetUnits> files, UnitLevel level) {
    long[] a = new long[workload.queries().size()];
    for (ParquetUnits f : files) {
      if (f.rows.size() == 0) {
        continue;
      }
      if (level == UnitLevel.FILE) {
        count(workload, f.rows, 0, f.rows.size(), 1L, a);
      } else {
        for (int g = 0; g < f.rowGroups(); g++) {
          count(workload, f.rows, f.rowGroupStart(g), f.rowGroupEnds[g], 1L, a);
        }
      }
    }
    return a;
  }

  /** Per query, compressed bytes across all columns of retained units, or narrow columns if {@code narrow}. */
  public static long[] keptBytes(
      Workload workload, List<ParquetUnits> files, UnitLevel level, boolean narrow) {
    long[] out = new long[workload.queries().size()];
    for (ParquetUnits f : files) {
      if (f.rows.size() == 0) {
        continue;
      }
      if (level == UnitLevel.FILE) {
        long w = 0L;
        for (int g = 0; g < f.rowGroups(); g++) {
          w += narrow ? f.rgNarrowBytes[g] : f.rgCompressedBytes[g];
        }
        count(workload, f.rows, 0, f.rows.size(), w, out);
      } else {
        for (int g = 0; g < f.rowGroups(); g++) {
          long w = narrow ? f.rgNarrowBytes[g] : f.rgCompressedBytes[g];
          count(workload, f.rows, f.rowGroupStart(g), f.rowGroupEnds[g], w, out);
        }
      }
    }
    return out;
  }

  /** Workload-weighted sum {@code sum_q w_q * v[q]}, the advisor's score of per-query counts. */
  public static double weighted(Workload workload, long[] v) {
    double s = 0;
    List<Query> queries = workload.queries();
    for (int q = 0; q < queries.size(); q++) {
      s += queries.get(q).weight * v[q];
    }
    return s;
  }

  /**
   * Compares the chosen candidate's prediction ({@code V_q}, units, score) with the files the
   * engine wrote ({@code A_q}, units, score, key order), appends the comparison as one JSON line to
   * {@code target/layout-report.jsonl} and returns it.
   */
  public static Map<String, Object> report(
      String engine,
      AdvisorRequest request,
      Decision decision,
      LayoutModel model,
      List<ParquetUnits> files) {
    CandidateResult c = decision.chosen;
    UnitLevel level = c.writer.level;
    long[] actual = kept(request.workload, files, level);
    int nonEmpty = 0;
    int unsorted = 0;
    for (ParquetUnits f : files) {
      if (f.rows.size() > 0) {
        nonEmpty++;
        if (firstDescent(model, f.rows) >= 0) {
          unsorted++;
        }
      }
    }
    Map<String, Object> r = new LinkedHashMap<>();
    r.put("engine", engine);
    r.put("method", c.methodId);
    r.put("model", c.model);
    r.put("scope", c.scope);
    r.put("guarantee", c.guarantee);
    r.put("tasks", c.writer.tasks);
    r.put("level", level);
    r.put("files", nonEmpty);
    r.put("unsortedFiles", unsorted);
    r.put("overlap", overlap(model, files));
    r.put("predictedUnits", c.units);
    r.put("actualUnits", units(files, level));
    r.put("predictedV", list(c.v));
    r.put("actualA", list(actual));
    r.put("predictedScore", c.score);
    r.put("actualScore", weighted(request.workload, actual));
    String line = Json.write(r);
    System.out.println("layout-report " + line);
    try {
      Path out = Paths.get("target", "layout-report.jsonl");
      Files.createDirectories(out.getParent());
      Files.write(
          out,
          Collections.singletonList(line),
          StandardCharsets.UTF_8,
          StandardOpenOption.CREATE,
          StandardOpenOption.APPEND);
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
    return r;
  }

  private static List<Long> list(long[] values) {
    List<Long> out = new ArrayList<>();
    for (long x : values) {
      out.add(x);
    }
    return out;
  }

  /**
   * Queries whose kept units in the written files exceed the chosen candidate's bound ({@code A_q >
   * V_q}); empty when the score bounds every query.
   */
  public static List<String> violations(
      AdvisorRequest request, Decision decision, List<ParquetUnits> files) {
    CandidateResult c = decision.chosen;
    long[] actual = kept(request.workload, files, c.writer.level);
    List<String> out = new ArrayList<>();
    for (int q = 0; q < actual.length; q++) {
      if (actual[q] > c.v[q]) {
        out.add("query " + q + ": A=" + actual[q] + " > V=" + c.v[q]);
      }
    }
    return out;
  }

  private static void count(
      Workload workload, Rows rows, int start, int end, long weight, long[] a) {
    ColumnBox ba = new ColumnBox();
    ColumnBox bb = new ColumnBox();
    for (int i = start; i < end; i++) {
      ba.add(workload.type(0), rows.a(i), rows.aNull(i));
      bb.add(workload.type(1), rows.b(i), rows.bNull(i));
    }
    Refutation.count(workload, ba, bb, weight, a);
  }
}
