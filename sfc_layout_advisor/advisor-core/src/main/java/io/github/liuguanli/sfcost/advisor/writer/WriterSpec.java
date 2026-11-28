package io.github.liuguanli.sfcost.advisor.writer;

import io.github.liuguanli.sfcost.advisor.json.Json;
import java.io.Serializable;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;

/**
 * Row-count model of the writer: {@code T} output tasks, {@code F} rows per file and {@code κ} rows
 * per row group. Within a task, files hold consecutive rows and row groups split each file.
 *
 * <p>Engines size files and row groups in bytes, so {@code F} and {@code κ} are exact only when
 * {@link #rowsExact} is set (for example, when the caller measured them or the engine supports a
 * row-count limit).
 */
public final class WriterSpec implements Serializable, Json.JsonValue {
  private static final long serialVersionUID = 1L;

  /** Output tasks for GLOBAL and RANGE_UNSORTED scopes; LOCAL and AS_IS use the input tasks. */
  public final int tasks;
  /** Rows per file; 0 means one file per task. */
  public final long rowsPerFile;
  /** Rows per row group; 0 means one row group per file. */
  public final long rowsPerRowGroup;
  public final UnitLevel level;
  /** True when {@code rowsPerFile}/{@code rowsPerRowGroup} are the engine's actual row counts. */
  public final boolean rowsExact;

  public WriterSpec(
      int tasks, long rowsPerFile, long rowsPerRowGroup, UnitLevel level, boolean rowsExact) {
    if (tasks < 1) {
      throw new IllegalArgumentException("tasks must be >= 1");
    }
    if (rowsPerFile < 0 || rowsPerRowGroup < 0) {
      throw new IllegalArgumentException("Row counts must be >= 0");
    }
    this.tasks = tasks;
    this.rowsPerFile = rowsPerFile;
    this.rowsPerRowGroup = rowsPerRowGroup;
    this.level = level;
    this.rowsExact = rowsExact;
  }

  public WriterSpec withTasks(int newTasks) {
    return new WriterSpec(newTasks, rowsPerFile, rowsPerRowGroup, level, rowsExact);
  }

  /** Receives the units of one task as half-open row ranges relative to the task start. */
  public interface UnitVisitor {
    void unit(long start, long end);
  }

  /** Visits the units of a task holding {@code rows} rows, in row order. */
  public void forEachUnit(long rows, UnitVisitor visitor) {
    long fileRows = rowsPerFile > 0 ? rowsPerFile : Math.max(rows, 1);
    for (long fileStart = 0; fileStart < rows; fileStart += fileRows) {
      long fileEnd = Math.min(rows, fileStart + fileRows);
      if (level == UnitLevel.FILE || rowsPerRowGroup == 0) {
        visitor.unit(fileStart, fileEnd);
        continue;
      }
      for (long start = fileStart; start < fileEnd; start += rowsPerRowGroup) {
        visitor.unit(start, Math.min(fileEnd, start + rowsPerRowGroup));
      }
    }
  }

  /** Number of units in a task holding {@code rows} rows. */
  public long unitsIn(long rows) {
    if (rows <= 0) {
      return 0;
    }
    if (rowsPerFile == 0) {
      return groupsIn(rows);
    }
    long fullFiles = rows / rowsPerFile;
    long tail = rows % rowsPerFile;
    return fullFiles * groupsIn(rowsPerFile) + (tail > 0 ? groupsIn(tail) : 0);
  }

  private long groupsIn(long fileRows) {
    if (level == UnitLevel.FILE || rowsPerRowGroup == 0) {
      return 1;
    }
    return (fileRows + rowsPerRowGroup - 1) / rowsPerRowGroup;
  }

  /** First rank of task {@code t} when {@code rows} sorted rows are split evenly over the tasks. */
  public long taskStart(long rows, int t) {
    // floor(t * rows / tasks) without overflow: rows = q * tasks + r.
    long q = rows / tasks;
    long r = rows % tasks;
    return q * t + (r * t) / tasks;
  }

  @Override
  public Object toJson() {
    Map<String, Object> m = new LinkedHashMap<>();
    m.put("tasks", tasks);
    m.put("rowsPerFile", rowsPerFile);
    m.put("rowsPerRowGroup", rowsPerRowGroup);
    m.put("unitLevel", level.name());
    m.put("rowsExact", rowsExact);
    return m;
  }

  public static WriterSpec fromJson(Map<?, ?> m) {
    int tasks = intOf(m.get("tasks"), 1);
    long rowsPerFile = longOf(m.get("rowsPerFile"), 0);
    long rowsPerRowGroup = longOf(m.get("rowsPerRowGroup"), 0);
    Object level = m.get("unitLevel");
    UnitLevel unitLevel =
        level == null ? UnitLevel.ROW_GROUP : UnitLevel.valueOf(level.toString().toUpperCase(Locale.ROOT));
    Object exact = m.get("rowsExact");
    return new WriterSpec(
        tasks, rowsPerFile, rowsPerRowGroup, unitLevel, exact != null && (Boolean) exact);
  }

  private static int intOf(Object o, int dflt) {
    return o == null ? dflt : ((Number) o).intValue();
  }

  private static long longOf(Object o, long dflt) {
    return o == null ? dflt : ((Number) o).longValue();
  }

  @Override
  public String toString() {
    return Json.write(toJson());
  }
}
