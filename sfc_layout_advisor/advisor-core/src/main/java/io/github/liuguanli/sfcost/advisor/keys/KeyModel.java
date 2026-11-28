package io.github.liuguanli.sfcost.advisor.keys;

import java.io.Serializable;

/**
 * Sort key of one engine layout. {@code (a, b)} are the two layout columns in the order the engine
 * feeds them to its curve; values travel as payloads (see {@code ColumnType}). Keys compare as
 * unsigned 192-bit integers {@code out[0], out[1], out[2]}.
 */
public interface KeyModel extends Serializable {
  void key(long a, boolean aNull, long b, boolean bNull, long[] out);
}
