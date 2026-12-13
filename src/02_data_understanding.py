
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, when, to_timestamp, sum as spark_sum

spark = (
    SparkSession.builder
    .appName("Olist-Data-Understanding")
    .master("spark://olist-spark-master:7077")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

HDFS_PATH = "hdfs://olist-namenode:9000/olist/raw/"

# Membaca dataset orders
orders = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(HDFS_PATH + "olist_orders_dataset.csv")
)

print("\n========== ANALYSIS 1: ORDER STATUS ==========")

orders.groupBy("order_status") \
    .count() \
    .orderBy(col("count").desc()) \
    .show(truncate=False)

print("\n========== ANALYSIS 2: TIMESTAMP COMPLETENESS ==========")

timestamp_columns = [
    "order_purchase_timestamp",
    "order_approved_at",
    "order_delivered_carrier_date",
    "order_delivered_customer_date",
    "order_estimated_delivery_date"
]

orders.select([
    spark_sum(
        when(col(c).isNull(), 1).otherwise(0)
    ).alias(c)
    for c in timestamp_columns
]).show(truncate=False)

print("\n========== ANALYSIS 3: DELIVERY DELAY ==========")

orders_clean = (
    orders
    .filter(col("order_status") == "delivered")
    .withColumn(
        "actual_delivery",
        to_timestamp("order_delivered_customer_date")
    )
    .withColumn(
        "estimated_delivery",
        to_timestamp("order_estimated_delivery_date")
    )
    .filter(
        col("actual_delivery").isNotNull() &
        col("estimated_delivery").isNotNull()
    )
    .withColumn(
        "is_late",
        when(
            col("actual_delivery") > col("estimated_delivery"),
            1
        ).otherwise(0)
    )
)

orders_clean.groupBy("is_late") \
    .count() \
    .orderBy("is_late") \
    .show()

print("Total valid delivered orders:", orders_clean.count())

spark.stop()
