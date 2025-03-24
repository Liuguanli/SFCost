#!/bin/bash

export SPARK_VERSION=3.4

# Check if an argument is provided
if [ $# -eq 0 ]; then
  echo "Please provide the path to the configuration JSON file as an argument."
  exit 1
fi


export SFC_TYPE=$1
export DATA_FILE_NAME=$2
export RANGE_QUERY_FILE_NAME=$3
export DIM=$4
export SCALA_FILE_NAME=$5
export DATA_TABLE_PATH="/media/liuguanli/DATA/hudi_files"


echo "SFC_TYPE: $SFC_TYPE"
echo "DATA_FILE_NAME: $DATA_FILE_NAME"
echo "RANGE_QUERY_FILE_NAME: $RANGE_QUERY_FILE_NAME"
echo "DIM: $DIM"
echo "SCALA_FILE_NAME: $SCALA_FILE_NAME"


# IFS=$'\n'

# {
#     echo ":load $SCALA_FILE_NAME"
# } |
# spark-shell --driver-memory 16g \
# --executor-memory 16g \
# --jars /home/research/Dropbox/projects/hudi/packaging/hudi-spark-bundle/target/hudi-spark$SPARK_VERSION-bundle_2.12-0.14.0.jar \
# --conf 'spark.serializer=org.apache.spark.serializer.KryoSerializer' \
# --conf 'spark.sql.catalog.spark_catalog=org.apache.spark.sql.hudi.catalog.HoodieCatalog' \
# --conf 'spark.sql.extensions=org.apache.spark.sql.hudi.HoodieSparkSessionExtension' \
# --conf 'spark.kryo.registrator=org.apache.spark.HoodieSparkKryoRegistrar' \
# --packages ch.cern.sparkmeasure:spark-measure_2.12:0.23 

# Run Spark Shell and execute the main function
# {
#     echo ":load ./scala/hudi/RunHudiTemplate.scala"
#     echo ":load $SCALA_FILE_NAME"
#     echo "val app = new RunHudiAmazonReviewsApp()"
#     echo "app.main(Array())"
#     echo ":quit"
# } 

{
    echo ":paste"
    cat ./scala/hudi/RunHudiTemplate.scala
    echo ""
    printf "\x04\n"  # Exit paste mode properly

    echo ":paste"
    cat ./scala/hudi/RunHudiAmazonReviews.scala
    echo ""
    printf "\x04\n"  # Exit paste mode properly

    echo "val app = new RunHudiAmazonReviews()"
    echo "app.run(sys.env.getOrElse(\"DATA_FILE_NAME\", \"/path/to/amazon_reviews.csv\"))"
    echo ":quit"
} | spark-shell --driver-memory 16g \
  --executor-memory 16g \
  --jars /home/research/Dropbox/projects/hudi/packaging/hudi-spark-bundle/target/hudi-spark$SPARK_VERSION-bundle_2.12-0.14.0.jar \
  --conf 'spark.serializer=org.apache.spark.serializer.KryoSerializer' \
  --conf 'spark.sql.catalog.spark_catalog=org.apache.spark.sql.hudi.catalog.HoodieCatalog' \
  --conf 'spark.sql.extensions=org.apache.spark.sql.hudi.HoodieSparkSessionExtension' \
  --conf 'spark.kryo.registrator=org.apache.spark.HoodieSparkKryoRegistrar' \
  --packages ch.cern.sparkmeasure:spark-measure_2.12:0.23

  # bash run_hudi_script.sh hc /media/liuguanli/T7/Ubuntu_Datasets/amazon_review/2023/amazon_review_all.csv amazon_range_1000_2_uniform_1_0.001x0.001.sql 2 ./scala/RunHudiAmazonReviews.scala
