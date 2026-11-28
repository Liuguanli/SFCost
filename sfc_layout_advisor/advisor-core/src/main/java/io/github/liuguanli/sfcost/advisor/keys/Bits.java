package io.github.liuguanli.sfcost.advisor.keys;

/** Bit-level helpers shared by the curve key models. Keys are {@code long[3]}: hi, mid, lo. */
public final class Bits {
  private Bits() {}

  /** Spreads the low 32 bits of {@code x} to the even bit positions of a {@code long}. */
  public static long spread32(long x) {
    long v = x & 0xFFFFFFFFL;
    v = (v | (v << 16)) & 0x0000FFFF0000FFFFL;
    v = (v | (v << 8)) & 0x00FF00FF00FF00FFL;
    v = (v | (v << 4)) & 0x0F0F0F0F0F0F0F0FL;
    v = (v | (v << 2)) & 0x3333333333333333L;
    v = (v | (v << 1)) & 0x5555555555555555L;
    return v;
  }

  /**
   * 128-bit interleave of two 64-bit words, most significant bit first, {@code x0} first. This is
   * the bit order of Hudi's {@code BinaryUtil.interleaving} and Iceberg's {@code
   * ZOrderByteUtils.interleaveBits} for two 8-byte columns.
   */
  public static void interleave64(long x0, long x1, long[] out) {
    out[0] = 0L;
    out[1] = (spread32(x0 >>> 32) << 1) | spread32(x1 >>> 32);
    out[2] = (spread32(x0) << 1) | spread32(x1);
  }

  /**
   * Skilling's AxesToTranspose for two axes, processing bit positions {@code bits-1 .. 1}. With
   * {@code bits = 63} this is davidmoten {@code HilbertCurve.bits(63)} (used by Hudi); with {@code
   * bits = 64} it is Iceberg's {@code HilbertByteUtils.axesToTranspose}.
   */
  public static void skilling2(long[] x, int bits) {
    for (int b = bits - 1; b > 0; b--) {
      long q = 1L << b;
      long p = q - 1;
      if ((x[0] & q) != 0) {
        x[0] ^= p;
      }
      if ((x[1] & q) != 0) {
        x[0] ^= p;
      } else {
        long t = (x[0] ^ x[1]) & p;
        x[0] ^= t;
        x[1] ^= t;
      }
    }
    x[1] ^= x[0];
    long t = 0;
    for (int b = bits - 1; b > 0; b--) {
      long q = 1L << b;
      if ((x[1] & q) != 0) {
        t ^= q - 1;
      }
    }
    x[0] ^= t;
    x[1] ^= t;
  }

  public static int compare(long[] a, long[] b) {
    int c = Long.compareUnsigned(a[0], b[0]);
    if (c != 0) {
      return c;
    }
    c = Long.compareUnsigned(a[1], b[1]);
    return c != 0 ? c : Long.compareUnsigned(a[2], b[2]);
  }

  public static String hex(long[] key) {
    return String.format("%016x%016x%016x", key[0], key[1], key[2]);
  }
}
