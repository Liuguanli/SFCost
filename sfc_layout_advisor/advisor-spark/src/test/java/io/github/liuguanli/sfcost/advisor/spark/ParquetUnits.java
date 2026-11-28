package io.github.liuguanli.sfcost.advisor.spark;

import io.github.liuguanli.sfcost.advisor.data.ColumnType;
import io.github.liuguanli.sfcost.advisor.data.Rows;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.util.ArrayList;
import java.util.List;
import org.apache.hadoop.conf.Configuration;
import org.apache.hadoop.fs.Path;
import org.apache.parquet.column.page.PageReadStore;
import org.apache.parquet.example.data.Group;
import org.apache.parquet.example.data.simple.convert.GroupRecordConverter;
import org.apache.parquet.hadoop.ParquetFileReader;
import org.apache.parquet.hadoop.metadata.BlockMetaData;
import org.apache.parquet.hadoop.metadata.ColumnChunkMetaData;
import org.apache.parquet.hadoop.util.HadoopInputFile;
import org.apache.parquet.io.ColumnIOFactory;
import org.apache.parquet.io.MessageColumnIO;
import org.apache.parquet.io.RecordReader;
import org.apache.parquet.schema.MessageType;

/** The two layout columns of one Parquet data file, in file order, with row-group boundaries. */
public final class ParquetUnits {
  public final String path;
  /** Rows in file order, as payloads of the request's column types. */
  public final Rows rows;
  /** Exclusive end row of each row group. */
  public final int[] rowGroupEnds;
  /** Total file length in bytes. */
  public final long fileBytes;
  /** Compressed byte size across all columns of each row group. */
  public final long[] rgCompressedBytes;
  /** Compressed byte size of narrow projection (id + two layout columns) of each row group. */
  public final long[] rgNarrowBytes;

  private ParquetUnits(
      String path,
      Rows rows,
      int[] rowGroupEnds,
      long fileBytes,
      long[] rgCompressedBytes,
      long[] rgNarrowBytes) {
    this.path = path;
    this.rows = rows;
    this.rowGroupEnds = rowGroupEnds;
    this.fileBytes = fileBytes;
    this.rgCompressedBytes = rgCompressedBytes;
    this.rgNarrowBytes = rgNarrowBytes;
  }

  public static ParquetUnits read(String path, String a, ColumnType ta, String b, ColumnType tb) {
    Configuration conf = new Configuration();
    HadoopInputFile inputFile;
    try {
      inputFile = HadoopInputFile.fromPath(new Path(path), conf);
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
    try (ParquetFileReader reader = ParquetFileReader.open(inputFile)) {
      long fileBytes = inputFile.getLength();
      List<BlockMetaData> blocks = reader.getFooter().getBlocks();
      long[] compBytes = new long[blocks.size()];
      long[] narrowBytes = new long[blocks.size()];
      for (int g = 0; g < blocks.size(); g++) {
        BlockMetaData blk = blocks.get(g);
        compBytes[g] = blk.getCompressedSize();
        long narrow = 0L;
        for (ColumnChunkMetaData col : blk.getColumns()) {
          String colName = col.getPath().toDotString();
          if (colName.equals(a) || colName.equals(b) || colName.equals("id")) {
            narrow += col.getTotalSize();
          }
        }
        narrowBytes[g] = narrow;
      }
      MessageType file = reader.getFooter().getFileMetaData().getSchema();
      MessageType projection = new MessageType(file.getName(), file.getType(a), file.getType(b));
      reader.setRequestedSchema(projection);
      MessageColumnIO io = new ColumnIOFactory().getColumnIO(projection, file);
      Rows rows = new Rows();
      List<Integer> ends = new ArrayList<>();
      PageReadStore pages;
      while ((pages = reader.readNextRowGroup()) != null) {
        RecordReader<Group> records =
            io.getRecordReader(pages, new GroupRecordConverter(projection));
        for (long i = 0; i < pages.getRowCount(); i++) {
          Group g = records.read();
          boolean aNull = g.getFieldRepetitionCount(0) == 0;
          boolean bNull = g.getFieldRepetitionCount(1) == 0;
          rows.add(aNull ? 0 : payload(g, 0, ta), aNull, bNull ? 0 : payload(g, 1, tb), bNull);
        }
        ends.add(rows.size());
      }
      return new ParquetUnits(
          path,
          rows,
          ends.stream().mapToInt(Integer::intValue).toArray(),
          fileBytes,
          compBytes,
          narrowBytes);
    } catch (IOException e) {
      throw new UncheckedIOException(e);
    }
  }

  public static List<ParquetUnits> readAll(
      List<String> paths, String a, ColumnType ta, String b, ColumnType tb) {
    List<ParquetUnits> out = new ArrayList<>();
    for (String p : paths) {
      out.add(read(p, a, ta, b, tb));
    }
    return out;
  }

  /** Payload as {@code SparkLayoutAdvisor} computes it; floats widen to double. */
  static long payload(Group g, int field, ColumnType type) {
    switch (type) {
      case INT:
        return g.getInteger(field, 0);
      case LONG:
        return g.getLong(field, 0);
      case FLOAT:
        return Double.doubleToRawLongBits(g.getFloat(field, 0));
      default:
        return Double.doubleToRawLongBits(g.getDouble(field, 0));
    }
  }

  public int rowGroups() {
    return rowGroupEnds.length;
  }

  public int rowGroupStart(int g) {
    return g == 0 ? 0 : rowGroupEnds[g - 1];
  }
}
