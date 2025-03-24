// package scala.hudi


import java.net.URI
import java.nio.file.{Files, Paths}
import java.util.logging.{Logger, FileHandler, SimpleFormatter}
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.hudi.{DataSourceReadOptions, DataSourceWriteOptions}
import scala.io.Source

// ✅ Abstract Base Class
abstract class RunHudiTemplate(tableName: String, outputPath: String, queryFileName: String)(implicit spark: SparkSession) {

  // ✅ Logger setup
  protected val logger: Logger = Logger.getLogger(s"RunHudi_$tableName")
  private val logFilePath = s"./log/hudi/${tableName}.log"
  private val fileHandler = new FileHandler(logFilePath, false)
  private val formatter = new SimpleFormatter()
  fileHandler.setFormatter(formatter)
  logger.addHandler(fileHandler)

  logger.info(s"🚀 Initializing RunHudiTemplate for table: $tableName")

  // ✅ Subclasses must implement this method
  def writeHudiTable(df: DataFrame): Unit

  // ✅ Load dataset
  def loadDataset(datasetPath: String): DataFrame = {
    logger.info(s"📂 Loading dataset from: $datasetPath")
    spark.read.option("header", "true").option("inferSchema", "true").csv(datasetPath)
  }

  // ✅ Get primary key (to be overridden in subclasses)
  def getPrimaryKey(df: DataFrame): String

  // ✅ Check and create output directory
  def checkOutputPath(): Unit = {
    val path = Paths.get(new URI(outputPath))
    if (Files.exists(path)) {
      logger.warning(s"⚠️ Output path exists: $outputPath, possible conflicts!")
    } else {
      logger.info(s"✅ Output path is available: $outputPath")
    }
  }

  // ✅ Run the complete Hudi workflow
  def run(datasetPath: String): Unit = {
    val df = loadDataset(datasetPath)
    // df.show(5)

    checkOutputPath()
    writeHudiTable(df)
    executeQueries()
  }

  // ✅ Query Execution: Process Queries on Hudi Table
  def executeQueries(): Unit = {
    logger.info(s"🔍 Executing queries from: $queryFileName")

    val sqlContent = Source.fromFile(queryFileName).mkString
    val sqlQueries = sqlContent.split("(?<=;)\\s*\n+").map(_.trim).filter(_.nonEmpty)

    logger.info(s"✅ Loaded ${sqlQueries.length} SQL queries from file: $queryFileName")

    val safeTableName = tableName.replace('-', '_')
    val rawSnapshotTableName = s"${safeTableName}_sql_snapshot"
    val dataSkippingSnapshotTableName = s"${safeTableName}_sql_snapshot_skipping"

    val readDf = spark.read.option("inferSchema", "true")
      .option(DataSourceReadOptions.ENABLE_DATA_SKIPPING.key(), "false")
      .format("hudi").load(outputPath)
    readDf.createOrReplaceTempView(rawSnapshotTableName)

    val readDfSkip = spark.read.option(DataSourceReadOptions.ENABLE_DATA_SKIPPING.key(), "true")
      .format("hudi").load(outputPath)
    readDfSkip.createOrReplaceTempView(dataSkippingSnapshotTableName)

    logger.info(s"📂 Registered Hudi Tables: $rawSnapshotTableName & $dataSkippingSnapshotTableName")

    case class QueryMetrics(bytesRead: Long, elapsedTime: Long, executorRunTime: Long, executorCpuTime: Long)
    
    val stageMetrics = ch.cern.sparkmeasure.StageMetrics(spark)

    def runQuery(queryName: String, sqlQuery: String): QueryMetrics = {
      logger.info(s"▶️ Running query: $queryName")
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

    for ((sqlQuery, index) <- sqlQueries.zipWithIndex) {
      val finalQuerySkipping = sqlQuery.replace("TABLE_PLACEHOLDER", dataSkippingSnapshotTableName)
      val finalQuery = sqlQuery.replace("TABLE_PLACEHOLDER", rawSnapshotTableName)

      logger.info(s"▶️ Executing Query #${index + 1} on Data Skipping Table")
      runQuery(s"Query ${index + 1} (Data Skipping)", finalQuerySkipping)

      logger.info(s"▶️ Executing Query #${index + 1} on Raw Snapshot Table")
      runQuery(s"Query ${index + 1}", finalQuery)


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
  }
}
