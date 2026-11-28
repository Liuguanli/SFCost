package io.github.liuguanli.sfcost.advisor.spark;

import static io.github.liuguanli.sfcost.advisor.spark.SparkTestSupport.assertSparkMatchesLocal;
import static io.github.liuguanli.sfcost.advisor.spark.SparkTestSupport.request;
import static io.github.liuguanli.sfcost.advisor.spark.SparkTestSupport.table;
import static org.junit.jupiter.api.Assertions.assertEquals;

import org.apache.spark.sql.Dataset;
import org.apache.spark.sql.Row;
import org.apache.spark.sql.SparkSession;
import org.junit.jupiter.api.AfterAll;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

/** The adapter under Spark's default Java serializer. */
class JavaSerializerTest {
  private static SparkSession spark;

  @BeforeAll
  static void startSpark() {
    spark = SparkTestSupport.start("advisor-java-serializer", false);
  }

  @AfterAll
  static void stopSpark() {
    SparkTestSupport.stop(spark);
  }

  @ParameterizedTest
  @ValueSource(strings = {"hudi", "delta"})
  void sparkPassesGiveTheLocalDecision(String system) {
    assertEquals(
        "org.apache.spark.serializer.JavaSerializer",
        spark.sparkContext().getConf().get("spark.serializer", "org.apache.spark.serializer.JavaSerializer"));
    Dataset<Row> data = table(spark);
    assertSparkMatchesLocal(data, request(system, data.schema()).build());
  }
}
