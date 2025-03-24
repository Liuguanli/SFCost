import org.apache.hadoop.fs.{FileStatus, Path}
// import org.apache.spark.sql.types.{StructType, StructField, DoubleType}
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


import org.apache.spark.scheduler.SparkListenerEvent

import org.apache.spark.scheduler.{SparkListener, SparkListenerTaskEnd, SparkListenerExecutorMetricsUpdate, SparkListenerJobStart, SparkListenerJobEnd}

import scala.collection.mutable

import org.apache.spark.sql.execution.ui.{SparkListenerSQLExecutionStart, SparkListenerSQLExecutionEnd, SparkListenerDriverAccumUpdates}


// --------------------
// Utility: 根据数据维度生成列名（例如二维生成 ["col0", "col1"]）
def genColNames(dim: Int): Array[String] = {
  (0 until dim).map(i => s"col$i").toArray
}

def genQueryColNames(colCount: Int): Array[String] = {
  if(colCount % 2 != 0)
    throw new IllegalArgumentException("查询文件列数必须为偶数")
  val d = colCount / 2
  val lowNames = for(i <- 1 to d) yield s"q${i}_low"
  val highNames = for(i <- 1 to d) yield s"q${i}_high"
  (lowNames ++ highNames).toArray
}

// --------------------
def constructQueryDynamic(params: Map[String, Any],
                          queryTableName: String,
                          datasetCols: Array[String],
                          queryColNames: Array[String]): String = {
  require(queryColNames.length % 2 == 0, "查询文件列数必须为偶数")
  val d = queryColNames.length / 2
  // 对于每个维度 i (从0到 d-1)，构造：
  // datasetCols(i) BETWEEN params(queryColNames(i)) AND params(queryColNames(i+d))
  val conditions = (0 until d).map { i =>
    s"${datasetCols(i)} BETWEEN ${params(queryColNames(i))} AND ${params(queryColNames(i + d))}"
  }
  s"SELECT * FROM $queryTableName WHERE " + conditions.mkString(" AND ")
}

// --------------------
// 初始化 SparkSession
// val spark = SparkSession.builder()
//   .appName("Hudi Data Management with Multi-Dimensional Dataset")
//   .master("local[*]")
//   .getOrCreate()

// --------------------
// 获取环境变量配置
val dim: Int = sys.env.getOrElse("DIM", "2").toInt
val hasHeader: Boolean = sys.env.getOrElse("HAS_HEADER", "false").toBoolean

val sfcType = sys.env.getOrElse("SFC_TYPE", "zc")
val dataFileName = "./data/datasets/" + sys.env.getOrElse("DATA_FILE_NAME", "data.csv")
val queryFileName = "./data/query/" + sys.env.getOrElse("RANGE_QUERY_FILE_NAME", "queries.csv")
val tableName = sfcType + "_" + dim + "D"

val outputPath = s"file:///home/pg/hudi/hudi_files/$tableName"

println(s"SFC Type: $sfcType")
println(s"Data file: $dataFileName")
println(s"Query file: $queryFileName")
println(s"Dimension: $dim")
println(s"Table name: $tableName")
println(s"Output path: $outputPath")


// --------------------
// 读取数据集（CSV）
// 如果数据有 header，则直接使用；否则，自动生成列名

val dfRaw = spark.read.option("header", hasHeader.toString).option("inferSchema", "true").csv(dataFileName)

val df: DataFrame = if (!hasHeader) {
  dfRaw.toDF(genColNames(dim): _*)
} else {
  dfRaw
}

df.show()

// --------------------
// 读取查询文件（假定没有 header，包含4列：x1,y1,x2,y2）
val queriesDFRaw = spark.read.option("header", "false").option("inferSchema", "true").csv(queryFileName)


// 根据查询文件列数生成默认列名
val queryColCount = queriesDFRaw.columns.length
val queryColNames = genQueryColNames(queryColCount)
val queriesDF = queriesDFRaw.toDF(queryColNames: _*)
println("Query file columns: " + queryColNames.mkString(", "))
// --------------------
// 假定查询文件的列顺序为：下界1...下界N，后续为上界1...上界N
val queryDim: Int = queryColCount / 2

// --------------------
// 统计查询数量
val numQueries = queriesDF.count().toInt

queriesDF.show()


val primaryKey = if (hasHeader) df.columns(0) else "col0"

def writeHudiTable(df: DataFrame,
                   tableName: String,
                   outputPath: String,
                   layoutOptStrategy: String,
                   commonOpts: Map[String, String]): Unit = {
  df.write.format("hudi")
    .option(DataSourceWriteOptions.TABLE_TYPE.key(), COW_TABLE_TYPE_OPT_VAL)
    .option("hoodie.table.name", tableName)
    .option(PRECOMBINE_FIELD.key(), primaryKey)
    .option(RECORDKEY_FIELD.key(), primaryKey)
    .option(DataSourceWriteOptions.PARTITIONPATH_FIELD.key(), "") // 非分区表
    .option("hoodie.clustering.inline", "true")
    .option("hoodie.clustering.inline.max.commits", "1")
    .option("hoodie.clustering.plan.strategy.small.file.limit", String.valueOf(1024 * 1024 * 1024))
    .option("hoodie.clustering.plan.strategy.target.file.max.bytes", String.valueOf(128 * 1024 * 1024))
    .option("hoodie.clustering.plan.strategy.max.num.groups", String.valueOf(4096))
    .option(HoodieClusteringConfig.LAYOUT_OPTIMIZE_ENABLE.key, "true")
    .option(HoodieClusteringConfig.LAYOUT_OPTIMIZE_STRATEGY.key, layoutOptStrategy)
    // 使用数据集前两列作为聚类排序字段
    .option(HoodieClusteringConfig.PLAN_STRATEGY_SORT_COLUMNS.key, df.columns.take(2).mkString(","))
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
  writeHudiTable(df, tableName, outputPath, layoutOptStrategy, commonOpts)
} else {
  println("File exists")
}

// --------------------
// Helper: 修改表名格式（例如替换 '-'）
def safeTableName(s: String) = s.replace('-', '_')

// --------------------
// 读取 Hudi 表为临时视图（分别启用和禁用数据跳过）
val readDf: DataFrame = spark.read.option("inferSchema", "true").option(DataSourceReadOptions.ENABLE_DATA_SKIPPING.key(), "false").format("hudi").load(outputPath)
  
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
// 执行查询：遍历查询文件的每一行，针对两个临时视图均执行查询
val datasetCols: Array[String] = df.columns

// 读取查询文件后，生成的列名已经是 queryColNames（例如：Array("q1_low", "q2_low", "q1_high", "q2_high")）
println("Query file columns: " + queryColNames.mkString(", "))

// 定义用于存储指标的 case class
case class QueryMetrics(bytesRead: Long, elapsedTime: Long, executorRunTime: Long, executorCpuTime: Long)

// --------------------
// 执行查询并采集指标的函数
def runQuery(queryName: String, sqlQuery: String): QueryMetrics = {
  println(s"Running query: $queryName")
  stageMetrics.runAndMeasure {
    spark.sql(sqlQuery).show()
  }
  val metrics = stageMetrics.aggregateStageMetrics()
  val bytesRead: Long = metrics.get("bytesRead").getOrElse(0L)
  val elapsedTime: Long = metrics.get("elapsedTime").getOrElse(0L)
  val executorRunTime: Long = metrics.get("executorRunTime").getOrElse(0L)
  val executorCpuTime: Long = metrics.get("executorCpuTime").getOrElse(0L)
  println(s"Metrics for $queryName:")
  println(s"Bytes Read: $bytesRead")
  println(s"Elapsed Time: $elapsedTime ms")
  println(s"Executor Run Time: $executorRunTime ms")
  println(s"Executor CPU Time: $executorCpuTime ms")
  QueryMetrics(bytesRead, elapsedTime, executorRunTime, executorCpuTime)
}


// 定义累计指标和计数器
var totalBytesRead: Long = 0
var totalElapsedTime: Long = 0
var totalExecutorRunTime: Long = 0
var totalExecutorCpuTime: Long = 0
var totalBytesReadDataSkipping: Long = 0
var totalElapsedTimeDataSkipping: Long = 0
var totalExecutorRunTimeDataSkipping: Long = 0
var totalExecutorCpuTimeDataSkipping: Long = 0
var totalCount: Int = 0

val queriesWithIndex = queriesDF.collect().zipWithIndex
for ((row, index) <- queriesWithIndex) {
  // 使用生成的 queryColNames 从每行获取参数
  val params = row.getValuesMap[Any](queryColNames)

  // 调用构造查询函数，传入 params、表名、数据集列名和查询文件列名


  val sqlQuerySkipping = constructQueryDynamic(params, dataSkippingSnapshotTableName, datasetCols, queryColNames)
  val metricsDataSkipping = runQuery(s"Dynamic Query ${index + 1} (Data Skipping)", sqlQuerySkipping)
  totalBytesReadDataSkipping += metricsDataSkipping.bytesRead
  totalElapsedTimeDataSkipping += metricsDataSkipping.elapsedTime
  totalExecutorRunTimeDataSkipping += metricsDataSkipping.executorRunTime
  totalExecutorCpuTimeDataSkipping += metricsDataSkipping.executorCpuTime

  val sqlQuery = constructQueryDynamic(params, rawSnapshotTableName, datasetCols, queryColNames)
  val metrics = runQuery(s"Dynamic Query ${index + 1}", sqlQuery)
  totalBytesRead += metrics.bytesRead
  totalElapsedTime += metrics.elapsedTime
  totalExecutorRunTime += metrics.executorRunTime
  totalExecutorCpuTime += metrics.executorCpuTime

    if (index == 1) {
      println("Break condition met, exiting loop.")
      break
  }

  totalCount += 1

}



if (totalCount > 0) {
  println(s"Average Bytes Read: ${totalBytesRead / totalCount}")
  println(s"Average Elapsed Time: ${totalElapsedTime / totalCount} ms")
  println(s"Average Executor Run Time: ${totalExecutorRunTime / totalCount} ms")
  println(s"Average Executor CPU Time: ${totalExecutorCpuTime / totalCount} ms")

  println(s"Average Bytes Read DataSkipping: ${totalBytesReadDataSkipping / totalCount}")
  println(s"Average Elapsed Time DataSkipping: ${totalElapsedTimeDataSkipping / totalCount} ms")
  println(s"Average Executor Run Time DataSkipping: ${totalExecutorRunTimeDataSkipping / totalCount} ms")
  println(s"Average Executor CPU Time DataSkipping: ${totalExecutorCpuTimeDataSkipping / totalCount} ms")
}



// spark.stop()


// val sfcType = sys.env.getOrElse("SFC_TYPE", "zc")
// val dataFileName = "./data/datasets/" + sys.env.getOrElse("DATA_FILE_NAME", " ")
// val queryFileName = "./data/query/" + sys.env.getOrElse("RANGE_QUERY_FILE_NAME", " ")
// val dim = sys.env.getOrElse("DIM", 2)
// val tableName = sfcType + "_" + dim + "_" + "D"


// val outputPath = s"file:///home/pg/hudi/hudi_files/$tableName"

// // val tableName = s"${sfcType}_${dim}"

// println(sfcType);
// println(dataFileName);
// println(queryFileName);
// println(dim);
// println(tableName);
// println(outputPath);

// val df = spark.read.option("header", "false").option("inferSchema", "true").csv(dataFileName).toDF("x", "y")

// df.show()

// val queriesDF = spark.read.option("header", "false").
//     option("inferSchema", "true").
//     csv(queryFileName).
//     toDF("x1", "y1", "x2", "y2")

// // queriesDF.show()

// val numQueries = queriesDF.count().toInt

// val commonOpts = Map(
//    "hoodie.compact.inline" -> "false",
//    "hoodie.bulk_insert.shuffle.parallelism" -> "10"
// )

// def writeHudiTable(df: DataFrame,
//                    tableName: String,
//                    outputPath: String,
//                    layoutOptStrategy: String,
//                    commonOpts: Map[String, String]): Unit = {
// //   val layout_opt = if (layoutOptStrategy == "default") {
// //     "false"
// //   } else {
// //     "true"
// //   }
//   df.write.format("hudi")
//   .option(DataSourceWriteOptions.TABLE_TYPE.key(), COW_TABLE_TYPE_OPT_VAL)
//   .option("hoodie.table.name", tableName)
//   .option(PRECOMBINE_FIELD.key(), "x")
//   .option(RECORDKEY_FIELD.key(), "x")
// //   .option(DataSourceWriteOptions.RECORDKEY_FIELD.key(), "x") // 记录键字段
// //   .option(DataSourceWriteOptions.PARTITIONPATH_FIELD.key(), "") // 非分区表
// //   .option(DataSourceWriteOptions.PRECOMBINE_FIELD.key(), "x") // 预合并字段
// //   .option(HoodieClusteringConfig.PLAN_STRATEGY_SORT_COLUMNS.key(), "x,y") // 聚类排序字段
//   .option("hoodie.clustering.inline", "true")
//   .option("hoodie.clustering.inline.max.commits", "1")
//   // NOTE: Small file limit is intentionally kept _ABOVE_ target file-size max threshold for Clustering,
//   // to force re-clustering
//   .option("hoodie.clustering.plan.strategy.small.file.limit", String.valueOf(1024 * 1024 * 1024))
//   .option("hoodie.clustering.plan.strategy.target.file.max.bytes", String.valueOf(128 * 1024 * 1024)) 
//   // NOTE: We're increasing cap on number of file-groups produced as part of the Clustering run to be able to accommodate for the
//   // whole dataset (~33Gb)
//   .option("hoodie.clustering.plan.strategy.max.num.groups", String.valueOf(4096))
//   .option(HoodieClusteringConfig.LAYOUT_OPTIMIZE_ENABLE.key, "true")
//   .option(HoodieClusteringConfig.LAYOUT_OPTIMIZE_STRATEGY.key, layoutOptStrategy)
//   .option(HoodieClusteringConfig.PLAN_STRATEGY_SORT_COLUMNS.key, "x,y")
//   .option(DataSourceWriteOptions.OPERATION.key(), DataSourceWriteOptions.BULK_INSERT_OPERATION_OPT_VAL)
//   .option(BULK_INSERT_SORT_MODE.key(), "NONE")
//   .options(commonOpts)
//    .mode(ErrorIfExists)
//   .save(outputPath)

// }

// val path = Paths.get(new URI(outputPath))
// val layoutOptStrategy="z-order"
// if (!Files.exists(path)) {
//   writeHudiTable(df, tableName, outputPath, layoutOptStrategy, commonOpts)
// } else {
//   println("File exists")
// }


// def safeTableName(s: String) = s.replace('-', '_')


// // // 定义模式
// // val schema = StructType(Array(
// //   StructField("x", DoubleType, nullable = true),
// //   StructField("y", DoubleType, nullable = true)
// // ))
// // Temp Table w/ Data Skipping DISABLED
// val readDf: DataFrame = spark.read.option("inferSchema", "true").option(DataSourceReadOptions.ENABLE_DATA_SKIPPING.key(), "false").format("hudi").load(outputPath)

// val rawSnapshotTableName = safeTableName(s"${tableName}_sql_snapshot")

// readDf.createOrReplaceTempView(rawSnapshotTableName)

// println(readDf.show());


// // Temp Table w/ Data Skipping ENABLED
// val readDfSkip: DataFrame =
//   spark.read.option(DataSourceReadOptions.ENABLE_DATA_SKIPPING.key(), "true").format("hudi").load(outputPath)

// val dataSkippingSnapshotTableName = safeTableName(s"${tableName}_sql_snapshot_skipping")

// readDfSkip.createOrReplaceTempView(dataSkippingSnapshotTableName)

// println(readDfSkip.show());


// val stageMetrics = ch.cern.sparkmeasure.StageMetrics(spark)

// // // Function to construct SQL query from parameters
// def constructQuery(params: Map[String, Any], queryTableName: String): String = {
//   // Example: Construct a query based on parameters
//   val x1 = params("x1")
//   val y1 = params("y1")
//   val x2 = params("x2")
//   val y2 = params("y2")
//   s"""
//   SELECT
//     x,
//     y
//   FROM
//     $queryTableName
//   WHERE
//     x BETWEEN $x1 
//     AND $x2
//     AND
//     y BETWEEN $y1
//     AND $y2
//   """
// }

// // // Function to execute a query and collect metrics
// def runQuery(queryName: String, sqlQuery: String): Unit = {
//   println(s"Running query: $queryName")

//   // Measure the execution of the query
//   stageMetrics.runAndMeasure {
//     spark.sql(sqlQuery).show()
//   }

//   // Aggregate and print metrics
//   val metrics = stageMetrics.aggregateStageMetrics()
//   val bytesRead: Long = metrics.get("bytesRead").getOrElse(0L)
//   val elapsedTime: Long = metrics.get("elapsedTime").getOrElse(0L)
//   val executorRunTime: Long = metrics.get("executorRunTime").getOrElse(0L)
//   val executorCpuTime: Long = metrics.get("executorCpuTime").getOrElse(0L)

//   println(s"Metrics for $queryName:")
//   println(s"Bytes Read: $bytesRead")
//   println(s"Elapsed Time: $elapsedTime ms")
//   println(s"Executor Run Time: $executorRunTime ms")
//   println(s"Executor CPU Time: $executorCpuTime ms")
// }


// val queriesWithIndex = queriesDF.collect().zipWithIndex
// for ((row, index) <- queriesWithIndex) {
//   val params = row.getValuesMap[Any](row.schema.fieldNames)

//   val sqlQuery = constructQuery(params, rawSnapshotTableName)

//   println(s"Query${index + 1} $sqlQuery")

//   runQuery(s"Query${index + 1}", sqlQuery)

//   val sqlQuerySkipping = constructQuery(params, dataSkippingSnapshotTableName)

//   println(s"Query${index + 1} $sqlQuerySkipping")

//   runQuery(s"Query${index + 1}", sqlQuerySkipping)

// }

// // // Don't forget to stop the SparkSession when done
// // spark.stop()

