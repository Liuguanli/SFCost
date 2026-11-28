package io.github.liuguanli.sfcost.advisor.sketch;

import io.github.liuguanli.sfcost.advisor.keys.KeyModel;
import io.github.liuguanli.sfcost.advisor.keys.LayoutKind;
import java.io.Serializable;

/**
 * One sort key over the two workload columns: a {@link LayoutKind} in a given column order, plus
 * its block boundaries. {@code swap} means the curve's first dimension is workload column 1.
 */
public final class LayoutModel implements Serializable {
  private static final long serialVersionUID = 1L;

  public final String id;
  public final LayoutKind kind;
  public final boolean swap;
  /** True when the key reproduces the engine's sort order exactly (not from sampled bounds). */
  public final boolean keyOrderExact;
  public final String note;
  private final KeyModel keys;
  private final KeyBlocks blocks;

  public LayoutModel(
      String id,
      LayoutKind kind,
      boolean swap,
      KeyModel keys,
      KeyBlocks blocks,
      boolean keyOrderExact,
      String note) {
    this.id = id;
    this.kind = kind;
    this.swap = swap;
    this.keys = keys;
    this.blocks = blocks;
    this.keyOrderExact = keyOrderExact;
    this.note = note;
  }

  public static String id(LayoutKind kind, String first, String second) {
    return kind.name() + "(" + first + "," + second + ")";
  }

  /** Key of a row given in workload column order. */
  public void key(long a, boolean aNull, long b, boolean bNull, long[] out) {
    if (swap) {
      keys.key(b, bNull, a, aNull, out);
    } else {
      keys.key(a, aNull, b, bNull, out);
    }
  }

  public int blockOf(long a, boolean aNull, long b, boolean bNull, long[] scratch) {
    key(a, aNull, b, bNull, scratch);
    return blocks.blockOf(scratch);
  }

  public KeyBlocks blocks() {
    return blocks;
  }
}
