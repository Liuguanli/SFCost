import org.apache.hadoop.fs.{FileStatus, Path}
import scala.collection.JavaConversions._
import org.apache.spark.sql.SaveMode._
import org.apache.hudi.{DataSourceReadOptions, DataSourceWriteOptions}
import org.apache.hudi.DataSourceWriteOptions._
import org.apache.hudi.common.fs.FSUtils
import org.apache.hudi.common.table.HoodieTableMetaClient
import org.apache.hudi.common.util.ClusteringUtils
import org.apache.hudi.config.HoodieClusteringConfig
import org.apache.hudi.config.HoodieWriteConfig._
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.SparkSession

import java.io.{File, FileOutputStream, PrintStream}
import java.nio.file.{Files, Paths}
import java.net.URI
import java.util.stream.Collectors
import scala.util.Random
import scala.util.control.Breaks._

import org.apache.spark.SparkConf
import org.apache.spark.SparkContext

import scala.io.Source

import org.apache.spark.scheduler.SparkListenerEvent

import org.apache.spark.scheduler.{SparkListener, SparkListenerTaskEnd, SparkListenerExecutorMetricsUpdate, SparkListenerJobStart, SparkListenerJobEnd}

import scala.collection.mutable

import org.apache.spark.sql.execution.ui.{SparkListenerSQLExecutionStart, SparkListenerSQLExecutionEnd, SparkListenerDriverAccumUpdates}
import java.util.logging.{Logger, FileHandler, SimpleFormatter}


// Logger Setup (Writes logs to both Console & File)
// Ensure the log directory exists
val logDir = new File("./log/hudi")
if (!logDir.exists()) {
  logDir.mkdirs() // Create directories if they do not exist
}

val logger: Logger = Logger.getLogger("HudiApplicationLogger")

// Create FileHandler with valid path
val logFilePath = "./log/hudi/osm.log"
val fileHandler = new FileHandler(logFilePath, false) // Append mode
val formatter = new SimpleFormatter()
fileHandler.setFormatter(formatter)

// Configure logger
logger.addHandler(fileHandler)
logger.setLevel(Level.INFO)

val dim: Int = sys.env.getOrElse("DIM", "2").toInt
val hasHeader: Boolean = sys.env.getOrElse("HAS_HEADER", "false").toBoolean

val sfcType = sys.env.getOrElse("SFC_TYPE", "zc")
val dataFileName = sys.env.getOrElse("DATA_FILE_NAME", "data.csv")
val queryFileName = "./data/query/" + sys.env.getOrElse("RANGE_QUERY_FILE_NAME", "queries.csv")
val tableName = sfcType + "_osm"


val dataTablePath = sys.env.getOrElse("DATA_TABLE_PATH", "")

val outputPath = s"file://$dataTablePath/$tableName"


println(s"SFC Type: $sfcType")
println(s"Data file: $dataFileName")
println(s"Query file: $queryFileName")
println(s"Dimension: $dim")
println(s"Table name: $tableName")
println(s"Output path: $outputPath")

logger.info(s"SFC Type: $sfcType")
logger.info(s"Data file: $dataFileName")
logger.info(s"Query file: $queryFileName")
logger.info(s"Dimension: $dim")
logger.info(s"Table name: $tableName")
logger.info(s"Output path: $outputPath")

println(s"Loading CSV from: $dataFileName")

val df = spark.read.option("header", "true").option("inferSchema", "true").csv(dataFileName)

println("DataFrame loaded successfully!")

df.printSchema()  

val dfNamed = df.toDF("longitude", "latitude")

val dfRenamed = dfNamed.columns.foldLeft(dfNamed) { (tempDf, colName) =>
  if (colName.matches("^-?[0-9]+\\.[0-9]+$")) { 
    val formattedColName = if (colName.toDouble >= 0) 
      s"Lon_${colName.replace(".", "_")}" 
    else 
      s"Lat_neg_${colName.replace("-", "").replace(".", "_")}" 

    tempDf.withColumnRenamed(colName, formattedColName)
  } else {
    tempDf
  }
}




def writeHudiTable(df: DataFrame,
                   tableName: String,
                   outputPath: String,
                   layoutOptStrategy: String,
                   commonOpts: Map[String, String]): Unit = {

  df.show(5) 


  val primaryKey = "longitude,latitude"

  df.write.format("hudi")
    .option(DataSourceWriteOptions.TABLE_TYPE.key(), COW_TABLE_TYPE_OPT_VAL)
    .option("hoodie.table.name", tableName)
    .option(PRECOMBINE_FIELD.key(), primaryKey) 
    .option(RECORDKEY_FIELD.key(), primaryKey)
    .option(DataSourceWriteOptions.PARTITIONPATH_FIELD.key(), "") 
    .option("hoodie.clustering.inline", "true")
    .option("hoodie.clustering.inline.max.commits", "1")
    .option("hoodie.clustering.plan.strategy.small.file.limit", String.valueOf(1024 * 1024 * 1024))
    .option("hoodie.clustering.plan.strategy.target.file.max.bytes", String.valueOf(128 * 1024 * 1024))
    .option("hoodie.clustering.plan.strategy.max.num.groups", String.valueOf(4096))
    .option(HoodieClusteringConfig.LAYOUT_OPTIMIZE_ENABLE.key, "true")
    .option(HoodieClusteringConfig.LAYOUT_OPTIMIZE_STRATEGY.key, layoutOptStrategy)
    .option(HoodieClusteringConfig.PLAN_STRATEGY_SORT_COLUMNS.key, "longitude,latitude")
    .option(DataSourceWriteOptions.OPERATION.key(), DataSourceWriteOptions.BULK_INSERT_OPERATION_OPT_VAL)
    .option(BULK_INSERT_SORT_MODE.key(), "NONE")
    .options(commonOpts)
    .mode(ErrorIfExists)
    .save(outputPath)
}


val commonOpts = Map(
   "hoodie.compact.inline" -> "false",
   "hoodie.bulk_insert.shuffle.parallelism" -> "10"
)

val path = Paths.get(new URI(outputPath))
val layoutOptStrategy = "z-order"
if (!Files.exists(path)) {
  writeHudiTable(dfRenamed, tableName, outputPath, layoutOptStrategy, commonOpts)
} else {
  println("File exists")
}

def safeTableName(s: String) = s.replace('-', '_')

val readDf: DataFrame = 
    spark.read.option("inferSchema", "true").option(DataSourceReadOptions.ENABLE_DATA_SKIPPING.key(), "false").format("hudi").load(outputPath)
  
val rawSnapshotTableName = safeTableName(s"${tableName}_sql_snapshot")
readDf.createOrReplaceTempView(rawSnapshotTableName)
println(readDf.show())

val readDfSkip: DataFrame = 
    spark.read.option(DataSourceReadOptions.ENABLE_DATA_SKIPPING.key(), "true").format("hudi").load(outputPath)
  
val dataSkippingSnapshotTableName = safeTableName(s"${tableName}_sql_snapshot_skipping")
readDfSkip.createOrReplaceTempView(dataSkippingSnapshotTableName)
println(readDfSkip.show())

// val stageMetrics = StageMetrics(spark)

val stageMetrics = ch.cern.sparkmeasure.StageMetrics(spark)


// --------------------
val datasetCols: Array[String] = df.columns

case class QueryMetrics(bytesRead: Long, elapsedTime: Long, executorRunTime: Long, executorCpuTime: Long)

// --------------------
def runQuery(queryName: String, sqlQuery: String): QueryMetrics = {
  // println(s"Running query: $queryName")
  stageMetrics.runAndMeasure {
    spark.sql(sqlQuery).show()
  }
  val metrics = stageMetrics.aggregateStageMetrics()
  val bytesRead: Long = metrics.get("bytesRead").getOrElse(0L)
  val elapsedTime: Long = metrics.get("elapsedTime").getOrElse(0L)
  val executorRunTime: Long = metrics.get("executorRunTime").getOrElse(0L)
  val executorCpuTime: Long = metrics.get("executorCpuTime").getOrElse(0L)
  // println(s"Metrics for $queryName:")
  // println(s"Bytes Read: $bytesRead")
  // println(s"Elapsed Time: $elapsedTime ms")
  // println(s"Executor Run Time: $executorRunTime ms")
  // println(s"Executor CPU Time: $executorCpuTime ms")
  QueryMetrics(bytesRead, elapsedTime, executorRunTime, executorCpuTime)
}


var totalBytesRead: Long = 0
var totalElapsedTime: Long = 0
var totalExecutorRunTime: Long = 0
var totalExecutorCpuTime: Long = 0
var totalBytesReadDataSkipping: Long = 0
var totalElapsedTimeDataSkipping: Long = 0
var totalExecutorRunTimeDataSkipping: Long = 0
var totalExecutorCpuTimeDataSkipping: Long = 0
var totalCount: Int = 0


val sqlContent = Source.fromFile(queryFileName).mkString

val sqlQueries = sqlContent.split("(?<=;)\\s*\n+").map(_.trim).filter(_.nonEmpty)

println(s"Loaded ${sqlQueries.length} SQL queries from file: $queryFileName")

sqlQueries.take(3).foreach(println)


// Loop all sql queries and execute them
for ((sqlQuery, index) <- sqlQueries.zipWithIndex) {

  // **Replace SQL table name**
  val finalQuerySkipping = sqlQuery.replace("osm", dataSkippingSnapshotTableName)
  val finalQuery = sqlQuery.replace("osm", rawSnapshotTableName)

  // println(s"Executing Query #${index + 1} on Data Skipping Table:")
  // println(finalQuerySkipping)

  // **Execute Data Skipping query**
  val metricsDataSkipping = runQuery(s"Dynamic Query ${index + 1} (Data Skipping)", finalQuerySkipping)
  totalBytesReadDataSkipping += metricsDataSkipping.bytesRead
  totalElapsedTimeDataSkipping += metricsDataSkipping.elapsedTime
  totalExecutorRunTimeDataSkipping += metricsDataSkipping.executorRunTime
  totalExecutorCpuTimeDataSkipping += metricsDataSkipping.executorCpuTime

  // println(s"Executing Query #${index + 1} on Raw Snapshot Table:")
  // println(finalQuery)

  // **Execute Snapshot query**
  val metrics = runQuery(s"Dynamic Query ${index + 1}", finalQuery)
  totalBytesRead += metrics.bytesRead
  totalElapsedTime += metrics.elapsedTime
  totalExecutorRunTime += metrics.executorRunTime
  totalExecutorCpuTime += metrics.executorCpuTime

  totalCount += 1

  // if (index == 0) {
  //   println("Break condition met, exiting loop.")
  //   break
  // }

}

println(s"Total SQL queries executed: $totalCount")


if (totalCount > 0) {
  println(s"Average Bytes Read: ${totalBytesRead / totalCount}")
  println(s"Average Elapsed Time: ${totalElapsedTime / totalCount} ms")
  println(s"Average Executor Run Time: ${totalExecutorRunTime / totalCount} ms")
  println(s"Average Executor CPU Time: ${totalExecutorCpuTime / totalCount} ms")

  println(s"Average Bytes Read DataSkipping: ${totalBytesReadDataSkipping / totalCount}")
  println(s"Average Elapsed Time DataSkipping: ${totalElapsedTimeDataSkipping / totalCount} ms")
  println(s"Average Executor Run Time DataSkipping: ${totalExecutorRunTimeDataSkipping / totalCount} ms")
  println(s"Average Executor CPU Time DataSkipping: ${totalExecutorCpuTimeDataSkipping / totalCount} ms")
  
  logger.info(s"=== Performance Metrics Summary ===")
  
  logger.info(s"Average Bytes Read: ${totalBytesRead / totalCount}")
  logger.info(s"Average Elapsed Time: ${totalElapsedTime / totalCount} ms")
  logger.info(s"Average Executor Run Time: ${totalExecutorRunTime / totalCount} ms")
  logger.info(s"Average Executor CPU Time: ${totalExecutorCpuTime / totalCount} ms")

  logger.info(s"Average Bytes Read DataSkipping: ${totalBytesReadDataSkipping / totalCount}")
  logger.info(s"Average Elapsed Time DataSkipping: ${totalElapsedTimeDataSkipping / totalCount} ms")
  logger.info(s"Average Executor Run Time DataSkipping: ${totalExecutorRunTimeDataSkipping / totalCount} ms")
  logger.info(s"Average Executor CPU Time DataSkipping: ${totalExecutorCpuTimeDataSkipping / totalCount} ms")

  logger.info(s"===================================")
} else {
  logger.warning("No queries executed, skipping performance summary.")
}