package io.github.liuguanli.sfcost.advisor.sketch;

import io.github.liuguanli.sfcost.advisor.data.ColumnBox;
import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import io.github.liuguanli.sfcost.advisor.data.Ordinals;
import io.github.liuguanli.sfcost.advisor.query.Workload;
import io.github.liuguanli.sfcost.advisor.score.Refutation;
import io.github.liuguanli.sfcost.advisor.score.Scorer;
import io.github.liuguanli.sfcost.advisor.writer.UnitLevel;
import io.github.liuguanli.sfcost.advisor.writer.WriterSpec;
import java.io.Serializable;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * Pass-2 accumulator for one task, mergeable across tasks. Feed the task's rows with {@link #add},
 * call {@link #finish()} at the end of the task, then merge the finished sketches.
 *
 * <ul>
 *   <li>GLOBAL and RANGE_UNSORTED candidates: per-block counts and boxes, merged over tasks;
 *   <li>LOCAL candidates: the task sorts its own rows, so V is computed from a per-task block
 *       table when the task finishes;
 *   <li>AS_IS candidates: exact boxes of consecutive input rows, evaluated as they stream. By
 *       default the as-is layout is a write of the input (each task's rows, in order, cut by the
 *       writer); after {@link #startFile} it is the table's existing files.
 * </ul>
 */
public final class TaskSketch implements Serializable {
  private static final long serialVersionUID = 1L;

  private transient SketchPlan plan;
  private final int blocksCheck;
  private final BlockTable[] tables;
  private final long[][] v;
  private final long[] units;
  private long rows;
  private int tasks;
  private boolean finished;
  /** Boxes (first, second column) of each existing file, or null if no file was marked. */
  private LinkedHashMap<String, ColumnBox[]> files;

  private transient BlockTable[] local;
  private transient UnitStream[] streams;
  private transient long[] scratch;
  private transient ColumnBox[] fileBox;

  TaskSketch(SketchPlan plan) {
    this.plan = plan;
    int models = plan.models().size();
    int candidates = plan.candidates().size();
    this.tables = new BlockTable[models];
    this.local = new BlockTable[models];
    this.v = new long[candidates][];
    this.units = new long[candidates];
    this.streams = new UnitStream[candidates];
    this.scratch = new long[3];
    int queries = plan.workload().queries().size();
    int check = 0;
    for (int m = 0; m < models; m++) {
      check = 31 * check + plan.models().get(m).blocks().blocks();
    }
    this.blocksCheck = check;
    for (int c = 0; c < candidates; c++) {
      PlannedCandidate cand = plan.candidates().get(c);
      if (cand.evaluatedPerTask()) {
        v[c] = new long[queries];
      }
    }
  }

  /**
   * Marks the following rows as read from {@code file}, an existing data file of the table, so the
   * AS_IS candidates describe the table's current files instead of a write of the input. At FILE
   * level each file is one unit with the exact box of its rows; the splits of a file, in this or
   * other tasks, are merged by name. At ROW_GROUP level each split is cut into row groups of the
   * writer's {@code rowsPerRowGroup} rows. Call it before the first row of each file or split.
   */
  public void startFile(String file) {
    if (finished) {
      throw new IllegalStateException("Task sketch already finished");
    }
    if (files == null) {
      if (rows > 0) {
        throw new IllegalStateException("Call startFile before the task's first row");
      }
      files = new LinkedHashMap<>();
    }
    fileBox = files.computeIfAbsent(file, k -> new ColumnBox[] {new ColumnBox(), new ColumnBox()});
    for (UnitStream s : streams) {
      if (s != null) {
        s.boundary();
      }
    }
  }

  public void add(long a, boolean aNull, long b, boolean bNull) {
    if (finished) {
      throw new IllegalStateException("Task sketch already finished");
    }
    rows++;
    Workload workload = plan.workload();
    ColumnType ta = workload.type(0);
    ColumnType tb = workload.type(1);
    if (fileBox != null) {
      fileBox[0].add(ta, a, aNull);
      fileBox[1].add(tb, b, bNull);
    }
    boolean aNaN = !aNull && Ordinals.isNaN(ta, a);
    boolean bNaN = !bNull && Ordinals.isNaN(tb, b);
    long ordA = aNull ? 0 : Ordinals.of(ta, a);
    long ordB = bNull ? 0 : Ordinals.of(tb, b);
    List<LayoutModel> models = plan.models();
    for (int m = 0; m < models.size(); m++) {
      boolean global = plan.needsGlobalTable(m);
      boolean perTask = plan.needsTaskTable(m);
      if (!global && !perTask) {
        continue;
      }
      LayoutModel model = models.get(m);
      int block = model.blockOf(a, aNull, b, bNull, scratch);
      if (global) {
        if (tables[m] == null) {
          tables[m] = new BlockTable(model.blocks().blocks());
        }
        tables[m].add(block, aNull, aNaN, ordA, bNull, bNaN, ordB);
      }
      if (perTask) {
        if (local[m] == null) {
          local[m] = new BlockTable(model.blocks().blocks());
        }
        local[m].add(block, aNull, aNaN, ordA, bNull, bNaN, ordB);
      }
    }
    List<PlannedCandidate> candidates = plan.candidates();
    for (int c = 0; c < candidates.size(); c++) {
      PlannedCandidate cand = candidates.get(c);
      if (cand.model >= 0) {
        continue;
      }
      if (files != null && cand.writer.level == UnitLevel.FILE) {
        // Counted per existing file by countFiles, after the files' splits are merged.
        continue;
      }
      if (streams[c] == null) {
        streams[c] = new UnitStream(cand.writer, workload, v[c], files != null);
      }
      streams[c].add(ta, a, aNull, tb, b, bNull);
    }
  }

  /** Completes the per-task candidates. Idempotent. */
  public TaskSketch finish() {
    if (finished) {
      return this;
    }
    List<PlannedCandidate> candidates = plan.candidates();
    for (int c = 0; c < candidates.size(); c++) {
      PlannedCandidate cand = candidates.get(c);
      if (cand.model < 0) {
        if (streams[c] != null) {
          units[c] += streams[c].finish();
        }
      } else if (cand.evaluatedPerTask() && local[cand.model] != null) {
        units[c] += Scorer.sorted(local[cand.model], cand.writer.withTasks(1), plan.workload(), v[c]);
      }
    }
    local = null;
    streams = null;
    fileBox = null;
    // Empty tasks write nothing, so they are not counted as input tasks.
    tasks = rows > 0 ? 1 : 0;
    finished = true;
    return this;
  }

  /** Merges a finished sketch of another task into this finished sketch. */
  public TaskSketch merge(TaskSketch other) {
    if (!finished || !other.finished) {
      throw new IllegalStateException("Finish task sketches before merging them");
    }
    if (other.blocksCheck != blocksCheck || other.v.length != v.length) {
      throw new IllegalArgumentException("Task sketches of different plans");
    }
    if (rows > 0 && other.rows > 0 && (files == null) != (other.files == null)) {
      throw new IllegalArgumentException("Task sketches with and without file boundaries");
    }
    if (other.files != null) {
      if (files == null) {
        files = new LinkedHashMap<>();
      }
      for (Map.Entry<String, ColumnBox[]> e : other.files.entrySet()) {
        ColumnBox[] mine = files.get(e.getKey());
        if (mine == null) {
          files.put(e.getKey(), e.getValue());
        } else {
          mine[0].merge(e.getValue()[0]);
          mine[1].merge(e.getValue()[1]);
        }
      }
    }
    for (int m = 0; m < tables.length; m++) {
      if (other.tables[m] == null) {
        continue;
      }
      if (tables[m] == null) {
        tables[m] = other.tables[m];
      } else {
        tables[m].merge(other.tables[m]);
      }
    }
    for (int c = 0; c < v.length; c++) {
      if (v[c] != null) {
        for (int q = 0; q < v[c].length; q++) {
          v[c][q] += other.v[c][q];
        }
      }
      units[c] += other.units[c];
    }
    rows += other.rows;
    tasks += other.tasks;
    return this;
  }

  public long rows() {
    return rows;
  }

  public int tasks() {
    return tasks;
  }

  public boolean finished() {
    return finished;
  }

  /** Merged block table of a model, or null if the model had no rows or needs none. */
  public BlockTable table(int model) {
    return tables[model];
  }

  /** Kept-unit counts of a per-task candidate. */
  public long[] perTaskV(int candidate) {
    return v[candidate] == null ? null : v[candidate].clone();
  }

  public long perTaskUnits(int candidate) {
    return units[candidate];
  }

  /** Number of non-empty existing files marked with {@link #startFile}, or -1 if none was marked. */
  public int files() {
    if (files == null) {
      return -1;
    }
    int n = 0;
    for (ColumnBox[] box : files.values()) {
      if (box[0].rows > 0) {
        n++;
      }
    }
    return n;
  }

  /**
   * Adds to {@code v} the existing files each query keeps (FILE-level AS_IS); returns the number of
   * non-empty files.
   */
  public long countFiles(Workload workload, long[] v) {
    long n = 0;
    if (files != null) {
      for (ColumnBox[] box : files.values()) {
        if (box[0].rows > 0) {
          Refutation.count(workload, box[0], box[1], 1, v);
          n++;
        }
      }
    }
    return n;
  }

  /** Streams consecutive input rows into units with exact boxes. */
  private static final class UnitStream {
    private final WriterSpec spec;
    private final Workload workload;
    private final long[] v;
    /** Rows come from existing files: units restart at each file, never at rowsPerFile. */
    private final boolean existing;
    private final ColumnBox boxA = new ColumnBox();
    private final ColumnBox boxB = new ColumnBox();
    private long inFile;
    private long inUnit;
    private long units;

    UnitStream(WriterSpec spec, Workload workload, long[] v, boolean existing) {
      this.spec = spec;
      this.workload = workload;
      this.v = v;
      this.existing = existing;
    }

    void add(ColumnType ta, long a, boolean aNull, ColumnType tb, long b, boolean bNull) {
      boxA.add(ta, a, aNull);
      boxB.add(tb, b, bNull);
      inFile++;
      inUnit++;
      boolean fileFull = !existing && spec.rowsPerFile > 0 && inFile == spec.rowsPerFile;
      boolean groupFull =
          spec.level == UnitLevel.ROW_GROUP
              && spec.rowsPerRowGroup > 0
              && inUnit == spec.rowsPerRowGroup;
      if (fileFull || groupFull) {
        emit();
        if (fileFull) {
          inFile = 0;
        }
      }
    }

    private void emit() {
      if (boxA.rows == 0) {
        return;
      }
      Refutation.count(workload, boxA, boxB, 1, v);
      units++;
      boxA.clear();
      boxB.clear();
      inUnit = 0;
    }

    /** A new existing file (or split) starts: its rows never share a unit with earlier rows. */
    void boundary() {
      emit();
      inFile = 0;
      inUnit = 0;
    }

    long finish() {
      emit();
      return units;
    }
  }
}
