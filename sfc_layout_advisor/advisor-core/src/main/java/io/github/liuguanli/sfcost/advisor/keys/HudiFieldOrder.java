package io.github.liuguanli.sfcost.advisor.keys;

/**
 * Column order of Hudi's space curves. {@code SpaceCurveSortingHelper} collects the sort columns
 * into a {@code HashMap<Integer, StructField>} keyed by the column's index in the DataFrame it
 * sorts, and feeds the curve in that map's iteration order: by bucket {@code index & 15} (table
 * size 16 for two entries), ties in configuration order.
 *
 * <p>That DataFrame starts with Hudi's meta columns (Hudi 1.2.1): the bulk_insert row writer always
 * prepends the five meta columns, as empty stubs when {@code hoodie.populate.meta.fields} is
 * false; clustering reads the table schema with the five meta columns, followed by {@code
 * _hoodie_operation} when {@code hoodie.allow.operation.metadata.field} is true.
 */
public final class HudiFieldOrder {
  /** Meta columns ahead of the data columns in the DataFrame Hudi sorts. */
  public static final int META_COLUMNS = 5;

  private HudiFieldOrder() {}

  /** Meta columns ahead of the data columns for bulk_insert or clustering. */
  public static int metaColumns(boolean clustering, boolean operationMetadataField) {
    return META_COLUMNS + (clustering && operationMetadataField ? 1 : 0);
  }

  /**
   * Returns true when the column listed second in {@code sort.columns} becomes the first curve
   * dimension. Positions are 0-based among the data columns (meta columns excluded).
   */
  public static boolean swapsConfigOrder(int firstSchemaPos, int secondSchemaPos, int metaColumns) {
    int first = (firstSchemaPos + metaColumns) & 15;
    int second = (secondSchemaPos + metaColumns) & 15;
    return second < first;
  }
}
