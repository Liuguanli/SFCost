package io.github.liuguanli.sfcost.advisor;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.liuguanli.sfcost.advisor.data.ColumnBox;
import io.github.liuguanli.sfcost.advisor.data.Rows;
import io.github.liuguanli.sfcost.advisor.score.Guarantee;
import io.github.liuguanli.sfcost.advisor.score.Refutation;
import io.github.liuguanli.sfcost.advisor.sketch.DomainStats;
import io.github.liuguanli.sfcost.advisor.sketch.SketchPlan;
import io.github.liuguanli.sfcost.advisor.sketch.TaskSketch;
import io.github.liuguanli.sfcost.advisor.writer.UnitLevel;
import io.github.liuguanli.sfcost.advisor.writer.WriterSpec;
import java.util.Random;
import org.junit.jupiter.api.Test;

/** The as-is layout of a table's existing files, marked with {@link TaskSketch#startFile}. */
class ExistingFilesTest {
  private static final int GROUP = 50;

  /** Rows of one existing file with u in [lo, lo + 40) and v in [0, 50), in random order. */
  private static Rows file(Random r, int lo, int n) {
    Rows rows = new Rows();
    for (int i = 0; i < n; i++) {
      rows.add(lo + r.nextInt(40), false, AdviceSessionTest.TYPES[1].payloadOf(r.nextInt(50)), false);
    }
    return rows;
  }

  /** V of the units made of rows [from, to) of each file, cut every {@code step} rows. */
  private static long[] expected(AdvisorRequest req, Rows[] files, int step, long[] units) {
    long[] v = new long[req.workload.queries().size()];
    for (Rows f : files) {
      for (int from = 0; from < f.size(); from += step) {
        ColumnBox a = new ColumnBox();
        ColumnBox b = new ColumnBox();
        for (int i = from; i < Math.min(f.size(), from + step); i++) {
          a.add(req.type(0), f.a(i), f.aNull(i));
          b.add(req.type(1), f.b(i), f.bNull(i));
        }
        Refutation.count(req.workload, a, b, 1, v);
        units[0]++;
      }
    }
    return v;
  }

  @Test
  void asIsMeasuresTheFilesNotTheInputTasks() {
    Random r = new Random(9);
    Rows[] files = {file(r, 0, 200), file(r, 30, 200), file(r, 60, 200)};
    // {task, file, from, to}: file 0 is split over tasks 0 and 1 at a row-group boundary, files 1
    // and 2 are packed into task 2, and task 3 reads nothing.
    int[][] splits = {{0, 0, 0, 100}, {1, 0, 100, 200}, {2, 1, 0, 200}, {2, 2, 0, 200}};
    int tasks = 4;
    for (UnitLevel level : UnitLevel.values()) {
      AdvisorRequest req =
          AdviceSessionTest.iceberg().writer(new WriterSpec(tasks, 0, GROUP, level, true)).build();
      try (AdviceSession s = LayoutAdvisor.open(req, null)) {
        DomainStats domain = s.newDomainStats();
        for (int t = 0; t < tasks; t++) {
          DomainStats stats = s.newDomainStats();
          long index = 0;
          for (int[] split : splits) {
            if (split[0] == t) {
              Rows f = files[split[1]];
              for (int i = split[2]; i < split[3]; i++) {
                stats.add(t, index++, f.a(i), f.aNull(i), f.b(i), f.bNull(i));
              }
            }
          }
          domain.merge(stats.trim());
        }
        SketchPlan p = s.plan(domain);
        TaskSketch merged = null;
        for (int t = 0; t < tasks; t++) {
          TaskSketch sketch = p.newTaskSketch();
          for (int[] split : splits) {
            if (split[0] == t) {
              sketch.startFile("file-" + split[1]);
              Rows f = files[split[1]];
              for (int i = split[2]; i < split[3]; i++) {
                sketch.add(f.a(i), f.aNull(i), f.b(i), f.bNull(i));
              }
            }
          }
          sketch.finish();
          merged = merged == null ? sketch : merged.merge(sketch);
        }
        Decision d = s.decide(merged);

        long[] units = new long[1];
        long[] v = expected(req, files, level == UnitLevel.FILE ? Integer.MAX_VALUE : GROUP, units);
        assertEquals(units[0], d.asIs.units, level.name());
        assertArrayEquals(v, d.asIs.v, level.name());
        assertEquals(3, d.stats.get("existingFiles"));
        assertEquals(3, merged.tasks());
        assertTrue(d.asIs.notes.get(0).startsWith("As-is: the table's 3 existing files"));
        boolean exact = level == UnitLevel.FILE;
        assertEquals(exact, d.asIs.unitsExact);
        assertEquals(exact ? Guarantee.UPPER_BOUND : Guarantee.ESTIMATE, d.asIs.guarantee);
      }
    }
  }

  @Test
  void fileBoundariesComeFirstAndEverywhere() {
    AdvisorRequest req = AdviceSessionTest.iceberg().build();
    try (AdviceSession s = LayoutAdvisor.open(req, null)) {
      DomainStats domain = s.newDomainStats();
      domain.add(0, 0, 5, false, AdviceSessionTest.TYPES[1].payloadOf(1), false);
      SketchPlan p = s.plan(domain);

      TaskSketch late = p.newTaskSketch();
      late.add(5, false, AdviceSessionTest.TYPES[1].payloadOf(1), false);
      assertThrows(IllegalStateException.class, () -> late.startFile("f"));

      TaskSketch marked = p.newTaskSketch();
      marked.startFile("f");
      marked.add(5, false, AdviceSessionTest.TYPES[1].payloadOf(1), false);
      TaskSketch plain = p.newTaskSketch();
      plain.add(6, false, AdviceSessionTest.TYPES[1].payloadOf(2), false);
      assertThrows(
          IllegalArgumentException.class, () -> marked.finish().merge(plain.finish()));
      assertEquals(-1, plain.files());
      assertEquals(1, marked.files());
    }
  }
}
