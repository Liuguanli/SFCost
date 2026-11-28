package io.github.liuguanli.sfcost.advisor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.liuguanli.sfcost.advisor.data.ColumnBox;
import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import io.github.liuguanli.sfcost.advisor.data.Ordinals;
import io.github.liuguanli.sfcost.advisor.data.Rows;
import io.github.liuguanli.sfcost.advisor.keys.Bits;
import io.github.liuguanli.sfcost.advisor.keys.KeyModel;
import io.github.liuguanli.sfcost.advisor.keys.KeyModels;
import io.github.liuguanli.sfcost.advisor.keys.LayoutKind;
import io.github.liuguanli.sfcost.advisor.keys.RangeBounds;
import io.github.liuguanli.sfcost.advisor.log.OperationLog;
import io.github.liuguanli.sfcost.advisor.query.Conjunct;
import io.github.liuguanli.sfcost.advisor.query.Query;
import io.github.liuguanli.sfcost.advisor.query.Workload;
import io.github.liuguanli.sfcost.advisor.score.Guarantee;
import io.github.liuguanli.sfcost.advisor.score.Refutation;
import io.github.liuguanli.sfcost.advisor.sketch.DomainStats;
import io.github.liuguanli.sfcost.advisor.sketch.SketchPlan;
import io.github.liuguanli.sfcost.advisor.sketch.TaskSketch;
import io.github.liuguanli.sfcost.advisor.writer.Scope;
import io.github.liuguanli.sfcost.advisor.writer.UnitLevel;
import io.github.liuguanli.sfcost.advisor.writer.WriterSpec;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.stream.Stream;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.Arguments;
import org.junit.jupiter.params.provider.MethodSource;

/**
 * Brute-force check of the block-box bound: simulate each candidate's layout row by row (sort by
 * the candidate's key with random tie order, cut into units, take exact min/max boxes) and compare
 * the kept units with the advisor's V.
 */
class AdvisorSimulationTest {
  static final String[] COLS = {"u", "v"};
  static final ColumnType[] TYPES = {ColumnType.INT, ColumnType.DOUBLE};
  static final int RANGE_ID_MAX = 1000;

  /** Rows as payload columns. */
  static final class Data {
    final long[] a;
    final boolean[] an;
    final long[] b;
    final boolean[] bn;

    Data(int n) {
      a = new long[n];
      an = new boolean[n];
      b = new long[n];
      bn = new boolean[n];
    }

    int size() {
      return a.length;
    }
  }

  static Data randomData(Random r, int n) {
    Data d = new Data(n);
    for (int i = 0; i < n; i++) {
      d.an[i] = r.nextDouble() < 0.05;
      d.a[i] = d.an[i] ? 0 : r.nextInt(41) - 20;
      d.bn[i] = r.nextDouble() < 0.03;
      double v;
      double p = r.nextDouble();
      if (p < 0.02) {
        v = Double.NaN;
      } else if (p < 0.05) {
        v = r.nextBoolean() ? 0.0 : -0.0;
      } else if (p < 0.5) {
        v = Math.round(r.nextGaussian() * 30) / 2.0;
      } else {
        v = r.nextGaussian() * 50;
      }
      d.b[i] = d.bn[i] ? 0 : TYPES[1].payloadOf(v);
    }
    return d;
  }

  static Workload randomWorkload(Random r, int queries) {
    StringBuilder text = new StringBuilder();
    for (int q = 0; q < queries; q++) {
      double[] weights = {0.5, 1, 2};
      text.append(weights[r.nextInt(3)]).append(" | ");
      List<String> preds = new ArrayList<>();
      int n = 1 + r.nextInt(2);
      for (int k = 0; k < n; k++) {
        if (r.nextBoolean()) {
          int x = r.nextInt(41) - 20;
          switch (r.nextInt(5)) {
            case 0:
              preds.add("u >= " + x + " AND u < " + (x + 1 + r.nextInt(8)));
              break;
            case 1:
              preds.add("u = " + x);
              break;
            case 2:
              preds.add("u > " + x + ".5");
              break;
            case 3:
              preds.add("u BETWEEN " + x + " AND " + (x + r.nextInt(6)));
              break;
            default:
              preds.add(x + " <= u");
          }
        } else {
          double x = Math.round(r.nextGaussian() * 400) / 10.0;
          switch (r.nextInt(5)) {
            case 0:
              preds.add("v >= " + x + " AND v < " + (x + 5));
              break;
            case 1:
              preds.add("v > 0");
              break;
            case 2:
              preds.add("v <= -0.0");
              break;
            case 3:
              preds.add("v BETWEEN " + x + " AND " + (x + 10));
              break;
            default:
              preds.add("v = " + x);
          }
        }
      }
      text.append(String.join(" AND ", preds)).append('\n');
    }
    return Workload.parseText(text.toString(), COLS, TYPES);
  }

  static List<Rows> tasks(Data d, int tasks) {
    Rows all = new Rows();
    for (int i = 0; i < d.size(); i++) {
      all.add(d.a[i], d.an[i], d.b[i], d.bn[i]);
    }
    return all.split(tasks);
  }

  /** Row-level semantics of a parsed query: every conjunct holds on a non-null value. */
  static boolean matches(Query q, Data d, int row) {
    for (Conjunct c : q.conjuncts) {
      boolean isNull = c.column == 0 ? d.an[row] : d.bn[row];
      if (isNull) {
        return false;
      }
      long ord = Ordinals.of(TYPES[c.column], c.column == 0 ? d.a[row] : d.b[row]);
      if (c.lower ? ord < c.bound : ord > c.bound) {
        return false;
      }
    }
    return true;
  }

  /**
   * Cuts each task (a list of row ids in layout order) into units and counts the units each query
   * keeps; also checks that a refuted unit holds no matching row.
   */
  static long[] actual(List<int[]> taskOrders, WriterSpec spec, Workload w, Data d, long[] units) {
    long[] v = new long[w.queries().size()];
    WriterSpec one = spec.withTasks(1);
    for (int[] order : taskOrders) {
      one.forEachUnit(
          order.length,
          (s, e) -> {
            ColumnBox ba = new ColumnBox();
            ColumnBox bb = new ColumnBox();
            for (long i = s; i < e; i++) {
              int row = order[(int) i];
              ba.add(TYPES[0], d.a[row], d.an[row]);
              bb.add(TYPES[1], d.b[row], d.bn[row]);
            }
            for (int q = 0; q < w.queries().size(); q++) {
              Query query = w.queries().get(q);
              if (Refutation.refutes(query, ba, bb)) {
                for (long i = s; i < e; i++) {
                  assertFalse(
                      matches(query, d, order[(int) i]),
                      "refuted unit holds a matching row for " + query.text);
                }
              } else {
                v[q]++;
              }
            }
            units[0]++;
          });
    }
    return v;
  }

  static RangeBounds bounds(Data d, int column) {
    long[] ords = new long[d.size()];
    int n = 0;
    for (int i = 0; i < d.size(); i++) {
      boolean isNull = column == 0 ? d.an[i] : d.bn[i];
      if (!isNull) {
        ords[n++] = Ordinals.of(TYPES[column], column == 0 ? d.a[i] : d.b[i]);
      }
    }
    long[] sorted = Arrays.copyOf(ords, n);
    Arrays.sort(sorted);
    return RangeBounds.determine(sorted, RANGE_ID_MAX);
  }

  /** Sorts row ids by the candidate's key; ties are broken randomly. */
  static int[] sortByKey(int[] rows, CandidateResult c, Data d, Random r) {
    LayoutKind kind = c.kind;
    boolean swap = c.model.startsWith(kind.name() + "(" + COLS[1] + ",");
    int first = swap ? 1 : 0;
    int second = 1 - first;
    RangeBounds r0 = kind.usesRangeIds() ? bounds(d, first) : null;
    RangeBounds r1 = kind.usesRangeIds() ? bounds(d, second) : null;
    KeyModel km =
        KeyModels.create(
            kind, TYPES[first], TYPES[second], r0, r1, KeyModels.deltaHilbertBits(RANGE_ID_MAX));
    List<Integer> ids = new ArrayList<>();
    for (int row : rows) {
      ids.add(row);
    }
    Collections.shuffle(ids, r);
    long[][] keys = new long[d.size()][];
    for (int row : rows) {
      long[] k = new long[3];
      if (swap) {
        km.key(d.b[row], d.bn[row], d.a[row], d.an[row], k);
      } else {
        km.key(d.a[row], d.an[row], d.b[row], d.bn[row], k);
      }
      keys[row] = k;
    }
    ids.sort((x, y) -> Bits.compare(keys[x], keys[y]));
    return ids.stream().mapToInt(Integer::intValue).toArray();
  }

  static int[] range(int start, int end) {
    int[] out = new int[end - start];
    for (int i = start; i < end; i++) {
      out[i - start] = i;
    }
    return out;
  }

  static void shuffle(int[] xs, Random r) {
    for (int i = xs.length - 1; i > 0; i--) {
      int j = r.nextInt(i + 1);
      int t = xs[i];
      xs[i] = xs[j];
      xs[j] = t;
    }
  }

  static AdvisorRequest request(
      String system, String version, Workload w, WriterSpec spec, int sampleSize, int maxBlocks) {
    AdvisorRequest.Builder b =
        AdvisorRequest.builder()
            .system(system, version)
            .sparkVersion("4.1.0")
            .workload(w)
            .writer(spec)
            .sketch(sampleSize, maxBlocks, 7)
            .delta(RANGE_ID_MAX, 100)
            .minImprovement(0);
    if (system.equals("hudi")) {
      b.hudi(new int[] {3, 1});
    }
    return b.build();
  }

  static Stream<Arguments> configurations() {
    List<Arguments> out = new ArrayList<>();
    String[][] systems = {
      {"hudi", "1.2.1"}, {"iceberg", "1.12.0"}, {"delta", "3.3.3"}, {"delta", "4.4.1"}
    };
    long seed = 1;
    for (String[] s : systems) {
      // Complete sample with one block per distinct key, and a small sample with coarse blocks.
      out.add(Arguments.of(s[0], s[1], 10_000, 4096, UnitLevel.ROW_GROUP, 1, seed++));
      out.add(Arguments.of(s[0], s[1], 60, 9, UnitLevel.ROW_GROUP, 1, seed++));
      out.add(Arguments.of(s[0], s[1], 200, 40, UnitLevel.FILE, 1, seed++));
      // Several output tasks, split evenly over the key order as the score models them.
      out.add(Arguments.of(s[0], s[1], 10_000, 4096, UnitLevel.ROW_GROUP, 4, seed++));
      out.add(Arguments.of(s[0], s[1], 60, 9, UnitLevel.FILE, 3, seed++));
    }
    return out.stream();
  }

  @ParameterizedTest(name = "{0} sample={2} blocks={3} {4} T={5}")
  @MethodSource("configurations")
  void scoreBoundsTheSimulatedLayouts(
      String system,
      String version,
      int sampleSize,
      int maxBlocks,
      UnitLevel level,
      int outputTasks,
      long seed) {
    Random r = new Random(seed);
    Data d = randomData(r, 700);
    Workload w = randomWorkload(r, 40);
    WriterSpec spec = new WriterSpec(outputTasks, 97, 23, level, true);
    int inputTasks = 3;
    AdvisorRequest req = request(system, version, w, spec, sampleSize, maxBlocks);
    Decision decision = LayoutAdvisor.adviseLocal(req, tasks(d, inputTasks), null);

    List<int[]> inputs = new ArrayList<>();
    for (int t = 0; t < inputTasks; t++) {
      inputs.add(range(d.size() * t / inputTasks, d.size() * (t + 1) / inputTasks));
    }
    boolean someCandidatePrunes = false;
    int sortedCandidates = 0;
    for (CandidateResult c : decision.ranked) {
      List<int[]> orders = new ArrayList<>();
      switch (c.scope) {
        case AS_IS:
          orders.addAll(inputs);
          break;
        case LOCAL:
          for (int[] in : inputs) {
            orders.add(sortByKey(in, c, d, r));
          }
          break;
        default:
          // GLOBAL and RANGE_UNSORTED: the key order cut into equal task ranges; a range-only
          // writer may emit each task's rows in any order.
          int[] sorted = sortByKey(range(0, d.size()), c, d, r);
          for (int t = 0; t < c.writer.tasks; t++) {
            int[] part =
                Arrays.copyOfRange(
                    sorted,
                    (int) c.writer.taskStart(sorted.length, t),
                    (int) c.writer.taskStart(sorted.length, t + 1));
            if (c.scope == Scope.RANGE_UNSORTED) {
              shuffle(part, r);
            }
            orders.add(part);
          }
          if (c.scope == Scope.GLOBAL) {
            sortedCandidates++;
          }
      }
      long[] units = {0};
      long[] a = actual(orders, c.writer, w, d, units);
      assertEquals(units[0], c.units, c.id + " unit count");
      if (c.scope == Scope.AS_IS) {
        assertArrayEquals(a, c.v, c.id + " is exact");
      }
      if (sampleSize >= d.size()) {
        assertTrue(c.keyOrderExact, c.id + " has a complete sample");
      }
      if (!c.keyOrderExact) {
        // The engine's key (Delta range ids from its own sample) may differ from the model's.
        assertEquals(Guarantee.ESTIMATE, c.guarantee, c.id);
      }
      long total = 0;
      for (int q = 0; q < a.length; q++) {
        if (c.keyOrderExact) {
          assertTrue(
              c.v[q] >= a[q], c.id + " query " + q + ": V=" + c.v[q] + " < actual " + a[q]);
        }
        assertTrue(c.v[q] <= c.units, c.id + " keeps more units than it has");
        total += c.v[q];
      }
      if (!c.isAsIs() && total < c.units * a.length) {
        someCandidatePrunes = true;
      }
      boolean unitsExact =
          req.writer.rowsExact
              && (c.scope == Scope.LOCAL || c.scope == Scope.AS_IS || c.writer.tasks == 1);
      assertEquals(unitsExact, c.unitsExact, c.id);
    }
    // Delta before 4.0 writes unsorted ranges only, and one range per task cannot prune when
    // there is a single task.
    boolean rangesOnly = system.equals("delta") && version.startsWith("3.");
    if (!(rangesOnly && outputTasks == 1)) {
      assertTrue(someCandidatePrunes, "no candidate prunes anything; the test data is degenerate");
    }
    if (!rangesOnly) {
      assertTrue(sortedCandidates >= 2, "expected sorted candidates for " + system + " " + version);
    }
    assertNotNull(decision.config);
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("systems")
  void mergeOrderDoesNotChangeTheScores(String system, String version) {
    Random r = new Random(99);
    Data d = randomData(r, 900);
    Workload w = randomWorkload(r, 25);
    AdvisorRequest req = request(system, version, w, new WriterSpec(2, 50, 0, UnitLevel.FILE, true), 120, 16);
    List<Rows> tasks = tasks(d, 5);
    Decision forward = run(req, tasks, false);
    Decision backward = run(req, tasks, true);
    assertEquals(forward.ranked.size(), backward.ranked.size());
    for (CandidateResult c : forward.ranked) {
      CandidateResult o = backward.candidate(c.id);
      assertNotNull(o, c.id);
      assertArrayEquals(c.v, o.v, c.id);
      assertEquals(c.units, o.units, c.id);
    }
    assertEquals(forward.chosen.id, backward.chosen.id);
  }

  static Stream<Arguments> systems() {
    return Stream.of(
        Arguments.of("hudi", "1.2.1"),
        Arguments.of("iceberg", "1.12.0"),
        Arguments.of("delta", "3.3.3"),
        Arguments.of("delta", "4.4.1"));
  }

  private static Decision run(AdvisorRequest req, List<Rows> tasks, boolean reverse) {
    try (AdviceSession s = LayoutAdvisor.open(req, OperationLog.inMemory())) {
      List<Integer> order = new ArrayList<>();
      for (int t = 0; t < tasks.size(); t++) {
        order.add(t);
      }
      if (reverse) {
        Collections.reverse(order);
      }
      DomainStats domain = null;
      for (int t : order) {
        Rows rows = tasks.get(t);
        DomainStats stats = s.newDomainStats();
        for (int i = 0; i < rows.size(); i++) {
          stats.add(t, i, rows.a(i), rows.aNull(i), rows.b(i), rows.bNull(i));
        }
        domain = domain == null ? stats.trim() : domain.merge(stats.trim());
      }
      SketchPlan plan = s.plan(domain);
      TaskSketch merged = null;
      for (int t : order) {
        Rows rows = tasks.get(t);
        TaskSketch sketch = plan.newTaskSketch();
        for (int i = 0; i < rows.size(); i++) {
          sketch.add(rows.a(i), rows.aNull(i), rows.b(i), rows.bNull(i));
        }
        sketch.finish();
        merged = merged == null ? sketch : merged.merge(sketch);
      }
      return s.decide(merged);
    }
  }

  @ParameterizedTest(name = "{0}")
  @MethodSource("systems")
  void guaranteesFollowTheEvidence(String system, String version) {
    Random r = new Random(5);
    Data d = randomData(r, 400);
    Workload w = randomWorkload(r, 10);
    Decision one =
        LayoutAdvisor.adviseLocal(
            request(system, version, w, new WriterSpec(1, 64, 0, UnitLevel.FILE, true), 10_000, 4096),
            tasks(d, 2),
            null);
    for (CandidateResult c : one.ranked) {
      boolean expected = c.verified && c.keyOrderExact && c.unitsExact;
      assertEquals(expected, c.guarantee == Guarantee.UPPER_BOUND, c.id);
    }
    Decision estimated =
        LayoutAdvisor.adviseLocal(
            request(system, version, w, new WriterSpec(4, 64, 0, UnitLevel.FILE, false), 10_000, 4096),
            tasks(d, 2),
            null);
    for (CandidateResult c : estimated.ranked) {
      assertEquals(Guarantee.ESTIMATE, c.guarantee, c.id + " with byte-sized units");
      assertFalse(c.notes.isEmpty(), c.id);
    }
    // An unverified release still gets candidates, but only estimates.
    String other = system.equals("hudi") ? "1.0.2" : system.equals("iceberg") ? "1.9.0" : "3.3.0";
    Decision unverified =
        LayoutAdvisor.adviseLocal(
            request(system, other, w, new WriterSpec(1, 64, 0, UnitLevel.FILE, true), 10_000, 4096),
            tasks(d, 2),
            null);
    for (CandidateResult c : unverified.ranked) {
      if (!c.isAsIs()) {
        assertFalse(c.verified, c.id);
        assertEquals(Guarantee.ESTIMATE, c.guarantee, c.id);
        assertTrue(
            c.notes.stream().anyMatch(n -> n.toLowerCase(Locale.ROOT).contains("not verified")),
            c.id);
      }
    }
  }
}
