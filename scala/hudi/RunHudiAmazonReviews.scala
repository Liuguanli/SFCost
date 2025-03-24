// package scala.hudi


import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.hudi.{DataSourceReadOptions, DataSourceWriteOptions}
import org.apache.hudi.config.HoodieClusteringConfig

// ✅ Import Base Class
// import scala.hudi.RunHudiTemplate
// import RunHudiTemplate




// ✅ Subclass for Amazon Reviews
class RunHudiAmazonReviews(implicit spark: SparkSession)
  extends RunHudiTemplate(
    sys.env.getOrElse("TABLE_NAME", "amazon_review"),
    s"file://${sys.env.getOrElse("DATA_TABLE_PATH", "")}/${sys.env.getOrElse("TABLE_NAME", "amazon_review")}",
    s"./data/query/" + sys.env.getOrElse("RANGE_QUERY_FILE_NAME", "queries.sql")
  ) {

  override def getPrimaryKey(df: DataFrame): String = {
    df.columns.find(_ == "review_id").getOrElse("user_id,asin,record_timestamp")
  }

  override def writeHudiTable(df: DataFrame): Unit = {
    val primaryKey = getPrimaryKey(df)
    logger.info(s"📂 Writing AmazonReviews DataFrame to Hudi: $tableName at $outputPath")

    df.write.format("hudi")
      .option(DataSourceWriteOptions.TABLE_TYPE.key(), "COPY_ON_WRITE")
      .option("hoodie.table.name", tableName)
      .option(DataSourceWriteOptions.PRECOMBINE_FIELD.key(), "record_timestamp")
      .option(DataSourceWriteOptions.RECORDKEY_FIELD.key(), primaryKey)
      .option(HoodieClusteringConfig.LAYOUT_OPTIMIZE_ENABLE.key, "true")
      .option(DataSourceWriteOptions.OPERATION.key(), DataSourceWriteOptions.BULK_INSERT_OPERATION_OPT_VAL)
      .mode("Append")
      .save(outputPath)

    logger.info(s"✅ AmazonReviews Hudi table written successfully: $tableName")
  }
}

// ✅ Main Application
object RunHudiAmazonReviewsApp {
  def main(args: Array[String]): Unit = {
    implicit val spark: SparkSession = SparkSession.builder()
      .appName("Hudi Amazon Reviews Writer")
      .config("spark.master", "local")
      .getOrCreate()

    // ✅ Run Amazon Reviews Hudi workflow
    val amazonRunner = new RunHudiAmazonReviews()
    amazonRunner.run(sys.env.getOrElse("DATA_FILE_NAME", "/path/to/amazon_reviews.csv"))

    spark.stop()
  }
}
