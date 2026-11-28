package io.github.liuguanli.sfcost.advisor.keys;

import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import io.github.liuguanli.sfcost.advisor.data.Ordinals;

/** Key models of the supported engine layouts. */
public final class KeyModels {
  private static final long MASK63 = 0x7FFFFFFFFFFFFFFFL;

  private KeyModels() {}

  /**
   * Builds the key model of {@code kind}; {@code ta}/{@code tb} are the types of the curve columns
   * in curve order. Delta models also need the per-column range bounds.
   */
  public static KeyModel create(
      LayoutKind kind, ColumnType ta, ColumnType tb, RangeBounds ra, RangeBounds rb, int rangeBits) {
    switch (kind) {
      case LINEAR:
        return new Linear(ta, tb);
      case HUDI_ZORDER:
        return new HudiZOrder(ta, tb);
      case HUDI_HILBERT:
        return new HudiHilbert(ta, tb);
      case ICEBERG_ZORDER:
        return new IcebergZOrder(ta, tb);
      case ICEBERG_HILBERT:
        return new IcebergHilbert(ta, tb);
      case DELTA_ZORDER:
        return new DeltaZOrder(ta, tb, ra, rb);
      case DELTA_HILBERT:
        return new DeltaHilbertKey(ta, tb, ra, rb, rangeBits);
      default:
        throw new IllegalArgumentException("No key model for " + kind);
    }
  }

  /** {@code ORDER BY a ASC NULLS FIRST, b ASC NULLS FIRST} in Spark SQL order (130 bits). */
  public static final class Linear implements KeyModel {
    private static final long serialVersionUID = 1L;
    private final ColumnType ta;
    private final ColumnType tb;

    public Linear(ColumnType ta, ColumnType tb) {
      this.ta = ta;
      this.tb = tb;
    }

    @Override
    public void key(long a, boolean aNull, long b, boolean bNull, long[] out) {
      long oa = aNull ? 0L : Ordinals.of(ta, a) ^ Long.MIN_VALUE;
      long ob = bNull ? 0L : Ordinals.of(tb, b) ^ Long.MIN_VALUE;
      long aSet = aNull ? 0L : 1L;
      long bSet = bNull ? 0L : 1L;
      out[0] = (aSet << 1) | (oa >>> 63);
      out[1] = (oa << 1) | bSet;
      out[2] = ob;
    }
  }

  /** Hudi Z-order, build method DIRECT ({@code SpaceCurveSortingHelper.createZCurveSortedRDD}). */
  public static final class HudiZOrder implements KeyModel {
    private static final long serialVersionUID = 1L;
    private final ColumnType ta;
    private final ColumnType tb;

    public HudiZOrder(ColumnType ta, ColumnType tb) {
      this.ta = ta;
      this.tb = tb;
    }

    @Override
    public void key(long a, boolean aNull, long b, boolean bNull, long[] out) {
      Bits.interleave64(
          EngineEncodings.hudiZOrder(ta, a, aNull), EngineEncodings.hudiZOrder(tb, b, bNull), out);
    }
  }

  /**
   * Hudi Hilbert, build method DIRECT: davidmoten {@code HilbertCurve.bits(63).dimensions(2)}. Bit 63
   * of each coordinate never reaches the index, so it is masked off.
   */
  public static final class HudiHilbert implements KeyModel {
    private static final long serialVersionUID = 1L;
    private final ColumnType ta;
    private final ColumnType tb;

    public HudiHilbert(ColumnType ta, ColumnType tb) {
      this.ta = ta;
      this.tb = tb;
    }

    @Override
    public void key(long a, boolean aNull, long b, boolean bNull, long[] out) {
      long[] x = {
        EngineEncodings.hudiHilbert(ta, a, aNull) & MASK63,
        EngineEncodings.hudiHilbert(tb, b, bNull) & MASK63
      };
      Bits.skilling2(x, 63);
      Bits.interleave64(x[0], x[1], out);
    }
  }

  /** Iceberg {@code rewrite_data_files} with {@code zorder(a, b)}. */
  public static final class IcebergZOrder implements KeyModel {
    private static final long serialVersionUID = 1L;
    private final ColumnType ta;
    private final ColumnType tb;

    public IcebergZOrder(ColumnType ta, ColumnType tb) {
      this.ta = ta;
      this.tb = tb;
    }

    @Override
    public void key(long a, boolean aNull, long b, boolean bNull, long[] out) {
      Bits.interleave64(
          EngineEncodings.icebergOrdered(ta, a, aNull),
          EngineEncodings.icebergOrdered(tb, b, bNull),
          out);
    }
  }

  /** Iceberg {@code rewrite_data_files} with {@code hilbert(a, b)} (64 bits per column). */
  public static final class IcebergHilbert implements KeyModel {
    private static final long serialVersionUID = 1L;
    private final ColumnType ta;
    private final ColumnType tb;

    public IcebergHilbert(ColumnType ta, ColumnType tb) {
      this.ta = ta;
      this.tb = tb;
    }

    @Override
    public void key(long a, boolean aNull, long b, boolean bNull, long[] out) {
      long[] x = {
        EngineEncodings.icebergOrdered(ta, a, aNull), EngineEncodings.icebergOrdered(tb, b, bNull)
      };
      Bits.skilling2(x, 64);
      Bits.interleave64(x[0], x[1], out);
    }
  }

  /** Delta {@code OPTIMIZE ... ZORDER BY (a, b)}: interleaved 32-bit range ids. */
  public static final class DeltaZOrder implements KeyModel {
    private static final long serialVersionUID = 1L;
    private final ColumnType ta;
    private final ColumnType tb;
    private final RangeBounds ra;
    private final RangeBounds rb;

    public DeltaZOrder(ColumnType ta, ColumnType tb, RangeBounds ra, RangeBounds rb) {
      this.ta = ta;
      this.tb = tb;
      this.ra = ra;
      this.rb = rb;
    }

    @Override
    public void key(long a, boolean aNull, long b, boolean bNull, long[] out) {
      int ia = ra.rangeId(aNull ? 0 : Ordinals.of(ta, a), aNull);
      int ib = rb.rangeId(bNull ? 0 : Ordinals.of(tb, b), bNull);
      out[0] = 0L;
      out[1] = 0L;
      out[2] = (Bits.spread32(ia) << 1) | Bits.spread32(ib);
    }
  }

  /** Delta liquid clustering: {@code hilbert_index(numBits, range ids)}. */
  public static final class DeltaHilbertKey implements KeyModel {
    private static final long serialVersionUID = 1L;
    private final ColumnType ta;
    private final ColumnType tb;
    private final RangeBounds ra;
    private final RangeBounds rb;
    private final int bits;

    public DeltaHilbertKey(
        ColumnType ta, ColumnType tb, RangeBounds ra, RangeBounds rb, int bits) {
      this.ta = ta;
      this.tb = tb;
      this.ra = ra;
      this.rb = rb;
      this.bits = bits;
    }

    @Override
    public void key(long a, boolean aNull, long b, boolean bNull, long[] out) {
      int ia = ra.rangeId(aNull ? 0 : Ordinals.of(ta, a), aNull);
      int ib = rb.rangeId(bNull ? 0 : Ordinals.of(tb, b), bNull);
      out[0] = 0L;
      out[1] = 0L;
      out[2] = DeltaHilbert.index(ia, ib, bits);
    }
  }

  /** Delta's {@code numBits} for {@code numRanges} range ids. */
  public static int deltaHilbertBits(int numRanges) {
    return Integer.numberOfTrailingZeros(Integer.highestOneBit(numRanges)) + 1;
  }
}
