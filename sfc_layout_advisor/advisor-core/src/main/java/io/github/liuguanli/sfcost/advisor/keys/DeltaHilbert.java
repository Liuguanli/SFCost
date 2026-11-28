package io.github.liuguanli.sfcost.advisor.keys;

import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;

/**
 * Port of Delta Lake's Hilbert state machine ({@code HilbertIndex.getStateGenerator(n)
 * .generateStateList().getNPointToDKeyStateMap}) and {@code translateNPointToDKey} for two
 * dimensions.
 */
public final class DeltaHilbert {
  private static final int N = 2;
  private static final int POINTS = 1 << N;
  /** {@code TABLE[state * 4 + z] = (h << 32) | nextState}. */
  private static final long[] TABLE = build();

  private DeltaHilbert() {}

  /** Hilbert key of two range ids with {@code bits} bits each, as Delta's {@code hilbert_index}. */
  public static long index(int p0, int p1, int bits) {
    long result = 0;
    int state = 0;
    for (int i = 0; i < bits; i++) {
      int shift = bits - 1 - i;
      int z = (((p0 >> shift) & 1) << 1) | ((p1 >> shift) & 1);
      long entry = TABLE[state * POINTS + z];
      result = (result << N) | (entry >>> 32);
      state = (int) (entry & 0xFFFFFFFFL);
    }
    return result;
  }

  private static final class Matrix {
    final int x2;
    final int dy;

    Matrix(int x2, int dy) {
      this.x2 = x2;
      this.dy = dy;
    }

    int transform(int e) {
      return rotl(e ^ x2, dy);
    }

    Matrix multiply(Matrix other) {
      return new Matrix(rotr(x2, other.dy) ^ other.x2, (dy + other.dy) % N);
    }

    boolean same(Matrix other) {
      return x2 == other.x2 && dy == other.dy;
    }
  }

  private static final class State {
    final int id;
    final Matrix matrix;
    int[] y;
    int[] x1;
    int[] next;

    State(int id, Matrix matrix) {
      this.id = id;
      this.matrix = matrix;
    }
  }

  private static int rotl(int i, int shift) {
    return ((i << shift) | (i >>> (N - shift))) & (POINTS - 1);
  }

  private static int rotr(int i, int shift) {
    return ((i >>> shift) | (i << (N - shift))) & (POINTS - 1);
  }

  private static int[] x2GrayCodes(int n) {
    if (n == 1) {
      return new int[] {0, 1, 0, 1};
    }
    int mask = 1 << (n - 1);
    int[] base = x2GrayCodes(n - 1);
    base[base.length - 1] = base[base.length - 2] + mask;
    int[] result = new int[base.length * 2];
    for (int i = 0; i < base.length; i++) {
      result[i] = base[i];
      result[result.length - 1 - i] = base[i] ^ mask;
    }
    return result;
  }

  private static State findOrAdd(List<State> states, ArrayDeque<State> queue, Matrix matrix) {
    for (State s : states) {
      if (s.matrix.same(matrix)) {
        return s;
      }
    }
    State created = new State(states.size(), matrix);
    states.add(created);
    queue.addLast(created);
    return created;
  }

  private static long[] build() {
    int[] x2s = x2GrayCodes(N);
    Matrix[] rowMatrix = new Matrix[POINTS];
    int[] rowX1 = new int[POINTS];
    for (int i = 0; i < POINTS; i++) {
      int x21 = x2s[i << 1];
      int x22 = x2s[(i << 1) + 1];
      rowX1[i] = i ^ (i >>> 1);
      rowMatrix[i] = new Matrix(x21, N - 1 - Integer.numberOfTrailingZeros(x21 ^ x22));
    }
    List<State> states = new ArrayList<>();
    ArrayDeque<State> queue = new ArrayDeque<>();
    State initial = new State(0, new Matrix(0, 0));
    states.add(initial);
    initial.y = new int[POINTS];
    initial.x1 = new int[POINTS];
    initial.next = new int[POINTS];
    for (int r = 0; r < POINTS; r++) {
      initial.y[r] = r;
      initial.x1[r] = rowX1[r];
    }
    for (int r = 0; r < POINTS; r++) {
      initial.next[r] = findOrAdd(states, queue, rowMatrix[r]).id;
    }
    while (!queue.isEmpty()) {
      State current = queue.removeFirst();
      current.y = new int[POINTS];
      current.x1 = new int[POINTS];
      current.next = new int[POINTS];
      for (int r = 0; r < POINTS; r++) {
        current.y[r] = r;
      }
      for (int i = 0; i < POINTS; i++) {
        int j = current.matrix.transform(i);
        int p = -1;
        for (int r = 0; r < POINTS; r++) {
          if (initial.x1[r] == j) {
            p = r;
            break;
          }
        }
        int py = initial.y[p];
        current.x1[py] = i;
        Matrix tm = states.get(initial.next[p]).matrix.multiply(current.matrix);
        current.next[py] = findOrAdd(states, queue, tm).id;
      }
    }
    long[] table = new long[POINTS * states.size()];
    for (State s : states) {
      for (int r = 0; r < POINTS; r++) {
        table[s.id * POINTS + s.x1[r]] = ((long) s.y[r] << 32) | s.next[r];
      }
    }
    return table;
  }
}
