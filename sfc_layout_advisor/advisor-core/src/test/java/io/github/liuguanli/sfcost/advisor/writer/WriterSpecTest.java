package io.github.liuguanli.sfcost.advisor.writer;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;

import io.github.liuguanli.sfcost.advisor.json.Json;
import java.util.Map;
import java.util.Random;
import org.junit.jupiter.api.Test;

class WriterSpecTest {
  @Test
  void unitsInMatchesTheVisitedUnits() {
    Random r = new Random(11);
    for (int trial = 0; trial < 2000; trial++) {
      long file = r.nextInt(4) == 0 ? 0 : 1 + r.nextInt(50);
      long group = r.nextInt(3) == 0 ? 0 : 1 + r.nextInt(20);
      UnitLevel level = r.nextBoolean() ? UnitLevel.FILE : UnitLevel.ROW_GROUP;
      WriterSpec spec = new WriterSpec(1, file, group, level, true);
      long rows = r.nextInt(300);
      long[] count = {0};
      long[] next = {0};
      spec.forEachUnit(
          rows,
          (s, e) -> {
            assertEquals(next[0], s, "units must tile the task");
            next[0] = e;
            count[0]++;
          });
      assertEquals(rows, next[0]);
      assertEquals(count[0], spec.unitsIn(rows), spec + " rows=" + rows);
    }
  }

  @Test
  void tasksSplitRowsEvenly() {
    WriterSpec spec = new WriterSpec(7, 0, 0, UnitLevel.FILE, true);
    long rows = 100;
    long total = 0;
    for (int t = 0; t < 7; t++) {
      long size = spec.taskStart(rows, t + 1) - spec.taskStart(rows, t);
      total += size;
      assertEquals(true, size == 14 || size == 15);
    }
    assertEquals(rows, total);
    assertEquals(Long.MAX_VALUE, new WriterSpec(3, 0, 0, UnitLevel.FILE, true).taskStart(Long.MAX_VALUE, 3));
  }

  @Test
  void jsonRoundTripAndValidation() {
    WriterSpec spec = new WriterSpec(4, 1000, 100, UnitLevel.ROW_GROUP, true);
    WriterSpec back = WriterSpec.fromJson((Map<?, ?>) Json.parse(Json.write(spec)));
    assertEquals(spec.toString(), back.toString());
    assertThrows(IllegalArgumentException.class, () -> new WriterSpec(0, 0, 0, UnitLevel.FILE, true));
    assertThrows(IllegalArgumentException.class, () -> new WriterSpec(1, -1, 0, UnitLevel.FILE, true));
  }
}
