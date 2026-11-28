package io.github.liuguanli.sfcost.advisor.keys;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import java.math.BigInteger;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;
import java.util.stream.Collectors;
import org.apache.iceberg.util.HilbertByteUtils;
import org.apache.iceberg.util.ZOrderByteUtils;
import org.davidmoten.hilbert.HilbertCurve;
import org.junit.jupiter.api.Test;

/** Checks each key model bit for bit against the engine code it ports. */
class KeyModelOracleTest {
  private static final ColumnType[] TYPES = ColumnType.values();
  private static final int SAMPLES = 20_000;

  /** A generated cell: payload plus null flag. */
  private static final class Cell {
    final long payload;
    final boolean isNull;

    Cell(long payload, boolean isNull) {
      this.payload = payload;
      this.isNull = isNull;
    }
  }

  static Cell cell(ColumnType type, Random random) {
    if (random.nextInt(25) == 0) {
      return new Cell(0, true);
    }
    switch (type) {
      case INT: {
        int[] specials = {0, 1, -1, Integer.MIN_VALUE, Integer.MAX_VALUE};
        int v = random.nextInt(8) == 0 ? specials[random.nextInt(specials.length)] : random.nextInt();
        return new Cell(v, false);
      }
      case LONG: {
        long[] specials = {0, 1, -1, Long.MIN_VALUE, Long.MAX_VALUE};
        long v =
            random.nextInt(8) == 0 ? specials[random.nextInt(specials.length)] : random.nextLong();
        return new Cell(v, false);
      }
      case FLOAT: {
        float[] specials = {
          0f, -0f, Float.NaN, Float.POSITIVE_INFINITY, Float.NEGATIVE_INFINITY, Float.MAX_VALUE,
          -Float.MAX_VALUE, Float.MIN_VALUE, -Float.MIN_VALUE, 1f, -1f
        };
        float v =
            random.nextInt(6) == 0
                ? specials[random.nextInt(specials.length)]
                : Float.intBitsToFloat(random.nextInt());
        return new Cell(Double.doubleToRawLongBits((double) v), false);
      }
      case DOUBLE: {
        double[] specials = {
          0d, -0d, Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY,
          Double.MAX_VALUE, -Double.MAX_VALUE, Double.MIN_VALUE, -Double.MIN_VALUE, 1d, -1d
        };
        double v;
        int pick = random.nextInt(6);
        if (pick == 0) {
          v = specials[random.nextInt(specials.length)];
        } else if (pick < 3) {
          v = Double.longBitsToDouble(random.nextLong());
        } else {
          v = (random.nextDouble() - 0.5) * 1e6;
        }
        return new Cell(Double.doubleToRawLongBits(v), false);
      }
      default:
        throw new AssertionError();
    }
  }

  private static byte[] key16(long[] key) {
    assertEquals(0L, key[0], "curve keys fit in 128 bits");
    return ByteBuffer.allocate(16).putLong(key[1]).putLong(key[2]).array();
  }

  // ------------------------------------------------------------- Iceberg (iceberg-core oracle)

  private static byte[] icebergBytes(ColumnType type, Cell c) {
    if (c.isNull) {
      return new byte[8];
    }
    ByteBuffer reuse = ByteBuffer.allocate(8);
    switch (type) {
      case INT:
        return ZOrderByteUtils.intToOrderedBytes((int) c.payload, reuse).array();
      case LONG:
        return ZOrderByteUtils.longToOrderedBytes(c.payload, reuse).array();
      case FLOAT:
        return ZOrderByteUtils.floatToOrderedBytes(
                (float) Double.longBitsToDouble(c.payload), reuse)
            .array();
      default:
        return ZOrderByteUtils.doubleToOrderedBytes(Double.longBitsToDouble(c.payload), reuse)
            .array();
    }
  }

  @Test
  void icebergZOrderMatchesZOrderByteUtils() {
    Random random = new Random(1);
    long[] key = new long[3];
    for (ColumnType ta : TYPES) {
      for (ColumnType tb : TYPES) {
        KeyModel model = new KeyModels.IcebergZOrder(ta, tb);
        for (int i = 0; i < SAMPLES; i++) {
          Cell a = cell(ta, random);
          Cell b = cell(tb, random);
          byte[] expected =
              ZOrderByteUtils.interleaveBits(
                  new byte[][] {icebergBytes(ta, a), icebergBytes(tb, b)},
                  16,
                  ByteBuffer.allocate(16));
          model.key(a.payload, a.isNull, b.payload, b.isNull, key);
          assertArrayEquals(expected, key16(key), ta + "/" + tb);
        }
      }
    }
  }

  @Test
  void icebergHilbertMatchesHilbertByteUtils() {
    Random random = new Random(2);
    long[] key = new long[3];
    for (ColumnType ta : TYPES) {
      for (ColumnType tb : TYPES) {
        KeyModel model = new KeyModels.IcebergHilbert(ta, tb);
        for (int i = 0; i < SAMPLES; i++) {
          Cell a = cell(ta, random);
          Cell b = cell(tb, random);
          byte[] expected =
              HilbertByteUtils.hilbertIndex(
                  new byte[][] {icebergBytes(ta, a), icebergBytes(tb, b)}, 64);
          model.key(a.payload, a.isNull, b.payload, b.isNull, key);
          assertArrayEquals(expected, key16(key), ta + "/" + tb);
        }
      }
    }
  }

  // ---------------------------------------------------------- Hudi Hilbert (davidmoten oracle)

  /** {@code SpaceCurveSortingHelper.mapColumnValueToLong}, transcribed. */
  private static long hudiLong(ColumnType type, Cell c) {
    if (c.isNull) {
      return Long.MAX_VALUE;
    }
    switch (type) {
      case INT:
      case LONG:
        return c.payload;
      case FLOAT:
        return Double.doubleToLongBits((float) Double.longBitsToDouble(c.payload));
      default:
        return Double.doubleToLongBits(Double.longBitsToDouble(c.payload));
    }
  }

  @Test
  void hudiHilbertMatchesDavidmoten() {
    Random random = new Random(3);
    HilbertCurve curve = HilbertCurve.bits(63).dimensions(2);
    long[] key = new long[3];
    for (ColumnType ta : TYPES) {
      for (ColumnType tb : TYPES) {
        KeyModel model = new KeyModels.HudiHilbert(ta, tb);
        for (int i = 0; i < SAMPLES / 4; i++) {
          Cell a = cell(ta, random);
          Cell b = cell(tb, random);
          BigInteger expected = curve.index(hudiLong(ta, a), hudiLong(tb, b));
          model.key(a.payload, a.isNull, b.payload, b.isNull, key);
          assertEquals(expected, new BigInteger(1, key16(key)), ta + "/" + tb);
        }
      }
    }
  }

  // -------------------------------------------- Hudi Z-order (BinaryUtil transcribed verbatim)

  private static byte[] toBytes(long val) {
    long temp = val;
    byte[] b = new byte[8];
    for (int i = 7; i > 0; i--) {
      b[i] = (byte) temp;
      temp >>>= 8;
    }
    b[0] = (byte) temp;
    return b;
  }

  private static byte[] toBytes(int val) {
    byte[] b = new byte[4];
    for (int i = 3; i > 0; i--) {
      b[i] = (byte) val;
      val >>>= 8;
    }
    b[0] = (byte) val;
    return b;
  }

  private static byte[] paddingTo8Byte(byte[] a) {
    if (a.length == 8) {
      return a;
    }
    byte[] result = new byte[8];
    System.arraycopy(a, 0, result, 8 - a.length, a.length);
    return result;
  }

  private static byte[] intTo8Byte(int a) {
    return paddingTo8Byte(toBytes(a ^ (1 << 31)));
  }

  private static byte[] longTo8Byte(long a) {
    return toBytes(a ^ (1L << 63));
  }

  private static byte[] doubleTo8Byte(double a) {
    byte[] temp = toBytes(Double.doubleToRawLongBits(a));
    if (a > 0) {
      temp[0] = (byte) (temp[0] ^ (1 << 7));
    }
    if (a < 0) {
      for (int i = 0; i < temp.length; i++) {
        temp[i] = (byte) ~temp[i];
      }
    }
    return temp;
  }

  private static byte updatePos(byte a, int apos, byte b, int bpos) {
    byte temp = (byte) (b & (1 << (7 - bpos)));
    if (apos < bpos) {
      temp = (byte) (temp << (bpos - apos));
    }
    if (apos > bpos) {
      temp = (byte) (temp >> (apos - bpos));
    }
    byte atemp = (byte) (a & (1 << (7 - apos)));
    if ((byte) (atemp ^ temp) == 0) {
      return a;
    }
    return (byte) (a ^ (1 << (7 - apos)));
  }

  private static byte[] interleaving(byte[][] buffer, int size) {
    int candidateSize = buffer.length;
    byte[] result = new byte[size * candidateSize];
    int resBitPos = 0;
    int totalBits = size * 8;
    for (int bitStep = 0; bitStep < totalBits; bitStep++) {
      int currentBytePos = bitStep / 8;
      int currentBitPos = bitStep % 8;
      for (int i = 0; i < candidateSize; i++) {
        int tempResBytePos = resBitPos / 8;
        int tempResBitPos = resBitPos % 8;
        result[tempResBytePos] =
            updatePos(
                result[tempResBytePos], tempResBitPos, buffer[i][currentBytePos], currentBitPos);
        resBitPos++;
      }
    }
    return result;
  }

  /** {@code SpaceCurveSortingHelper.mapColumnValueTo8Bytes}, transcribed. */
  private static byte[] hudi8Bytes(ColumnType type, Cell c) {
    switch (type) {
      case LONG:
        return longTo8Byte(c.isNull ? Long.MAX_VALUE : c.payload);
      case INT:
        return intTo8Byte(c.isNull ? Integer.MAX_VALUE : (int) c.payload);
      case FLOAT:
        return doubleTo8Byte(
            c.isNull ? Float.MAX_VALUE : (float) Double.longBitsToDouble(c.payload));
      default:
        return doubleTo8Byte(c.isNull ? Double.MAX_VALUE : Double.longBitsToDouble(c.payload));
    }
  }

  @Test
  void hudiZOrderMatchesBinaryUtil() {
    Random random = new Random(4);
    long[] key = new long[3];
    for (ColumnType ta : TYPES) {
      for (ColumnType tb : TYPES) {
        KeyModel model = new KeyModels.HudiZOrder(ta, tb);
        for (int i = 0; i < SAMPLES; i++) {
          Cell a = cell(ta, random);
          Cell b = cell(tb, random);
          byte[] expected = interleaving(new byte[][] {hudi8Bytes(ta, a), hudi8Bytes(tb, b)}, 8);
          model.key(a.payload, a.isNull, b.payload, b.isNull, key);
          assertArrayEquals(expected, key16(key), ta + "/" + tb);
        }
      }
    }
  }

  // ---------------------------------------------------------------------- Hudi column order

  @Test
  void hudiFieldOrderMatchesJdkHashMap() {
    for (int meta : new int[] {0, HudiFieldOrder.META_COLUMNS, HudiFieldOrder.META_COLUMNS + 1}) {
      for (int p = 0; p < 40; p++) {
        for (int q = 0; q < 40; q++) {
          if (p == q) {
            continue;
          }
          List<String> orderByCols = Arrays.asList("first", "second");
          Map<String, Integer> index = new LinkedHashMap<>();
          index.put("first", p + meta);
          index.put("second", q + meta);
          // Built exactly as SpaceCurveSortingHelper builds its fieldMap.
          Map<Integer, String> fieldMap =
              orderByCols.stream().collect(Collectors.toMap(index::get, e -> e));
          List<String> iteration = new ArrayList<>(fieldMap.values());
          boolean swapped = iteration.get(0).equals("second");
          assertEquals(swapped, HudiFieldOrder.swapsConfigOrder(p, q, meta), p + "," + q);
        }
      }
    }
  }

  // ---------------------------------------------------------------------------- Delta Hilbert

  @Test
  void deltaHilbertIsAContinuousBijection() {
    for (int bits = 1; bits <= 7; bits++) {
      int side = 1 << bits;
      int[][] pointOf = new int[side * side][];
      for (int x = 0; x < side; x++) {
        for (int y = 0; y < side; y++) {
          long h = DeltaHilbert.index(x, y, bits);
          assertTrue(h >= 0 && h < (long) side * side);
          assertNull(pointOf[(int) h], "duplicate index");
          pointOf[(int) h] = new int[] {x, y};
        }
      }
      for (int h = 1; h < side * side; h++) {
        int d =
            Math.abs(pointOf[h][0] - pointOf[h - 1][0])
                + Math.abs(pointOf[h][1] - pointOf[h - 1][1]);
        assertEquals(1, d, "consecutive Hilbert cells must be adjacent at bits=" + bits);
      }
      assertArrayEquals(new int[] {0, 0}, pointOf[0]);
    }
  }

  // ------------------------------------------------------------------------- Linear (Spark SQL)

  private static int sparkCompare(ColumnType type, Cell x, Cell y) {
    if (x.isNull || y.isNull) {
      return Boolean.compare(!x.isNull, !y.isNull);
    }
    if (type.isFloating()) {
      double dx = Double.longBitsToDouble(x.payload);
      double dy = Double.longBitsToDouble(y.payload);
      // Spark SQLOrderingUtil.compareDoubles: NaN = NaN, NaN largest, -0.0 = 0.0.
      if (dx == dy) {
        return 0;
      }
      if (Double.isNaN(dx)) {
        return Double.isNaN(dy) ? 0 : 1;
      }
      if (Double.isNaN(dy)) {
        return -1;
      }
      return dx < dy ? -1 : 1;
    }
    return Long.compare(x.payload, y.payload);
  }

  @Test
  void linearMatchesSparkAscendingNullsFirst() {
    Random random = new Random(5);
    long[] k1 = new long[3];
    long[] k2 = new long[3];
    for (ColumnType ta : TYPES) {
      for (ColumnType tb : TYPES) {
        KeyModel model = new KeyModels.Linear(ta, tb);
        for (int i = 0; i < SAMPLES; i++) {
          Cell a1 = cell(ta, random);
          Cell b1 = cell(tb, random);
          Cell a2 = random.nextInt(4) == 0 ? a1 : cell(ta, random);
          Cell b2 = cell(tb, random);
          int expected = sparkCompare(ta, a1, a2);
          if (expected == 0) {
            expected = sparkCompare(tb, b1, b2);
          }
          model.key(a1.payload, a1.isNull, b1.payload, b1.isNull, k1);
          model.key(a2.payload, a2.isNull, b2.payload, b2.isNull, k2);
          assertEquals(
              Integer.signum(expected), Integer.signum(Bits.compare(k1, k2)), ta + "/" + tb);
        }
      }
    }
  }
}
