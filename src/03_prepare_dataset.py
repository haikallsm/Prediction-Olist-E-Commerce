
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, sum as spark_sum, countDistinct, avg,
    when, to_timestamp, month, dayofweek, hour, 
    datediff
)

spark = (
    SparkSession.builder
    .appName("Olist-Data-Preprocessing")
    .master("spark://olist-spark-master:7077")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

BASE = "hdfs://olist-namenode:9000/olist/raw/"

# 1. Membaca dataset
orders = spark.read.option("header", True).option(
    "inferSchema", True
).csv(BASE + "olist_orders_dataset.csv")

customers = spark.read.option("header", True).option(
    "inferSchema", True
).csv(BASE + "olist_customers_dataset.csv")

items = spark.read.option("header", True).option(
    "inferSchema", True
).csv(BASE + "olist_order_items_dataset.csv")

products = spark.read.option("header", True).option(
    "inferSchema", True
).csv(BASE + "olist_products_dataset.csv")

sellers = spark.read.option("header", True).option(
    "inferSchema", True
).csv(BASE + "olist_sellers_dataset.csv")

# 2. Menyiapkan data pesanan dan customer
order_customer = (
    orders
    .join(
        customers.select("customer_id", "customer_state"),
        "customer_id",
        "left"
    )
)

# 3. Menggabungkan item dengan produk dan seller
item_details = (
    items
    .join(
        products.select(
            "product_id",
            "product_category_name",
            "product_weight_g"
        ),
        "product_id",
        "left"
    )
    .join(
        sellers.select("seller_id", "seller_state"),
        "seller_id",
        "left"
    )
    .join(
        order_customer.select(
            "order_id", "customer_state"
        ),
        "order_id",
        "left"
    )
)

# 4. Agregasi item menjadi satu baris per order
item_features = (
    item_details
    .groupBy("order_id")
    .agg(
        spark_sum("price").alias("total_price"),
        spark_sum("freight_value").alias("total_freight"),
        countDistinct("order_item_id").alias("item_count"),
        countDistinct("seller_id").alias("seller_count"),
        countDistinct("product_category_name").alias("category_count"),
        avg("product_weight_g").alias("avg_product_weight"),
        avg(
            when(
                col("seller_state") == col("customer_state"), 1.0
            ).otherwise(0.0)
        ).alias("same_state_ratio")
    )
)

# 5. Membentuk label keterlambatan
valid_orders = (
    order_customer
    .filter(col("order_status") == "delivered")
    .withColumn(
        "actual_delivery",
        to_timestamp("order_delivered_customer_date")
    )
    .withColumn(
        "estimated_delivery",
        to_timestamp("order_estimated_delivery_date")
    )
    .withColumn(
        "purchase_time",
        to_timestamp("order_purchase_timestamp")
    )
    .filter(
        col("actual_delivery").isNotNull()
        & col("estimated_delivery").isNotNull()
        & col("purchase_time").isNotNull()
    )
    .withColumn(
        "is_late",
        when(
            col("actual_delivery") > col("estimated_delivery"),
            1
        ).otherwise(0)
    )
)

# 6. Membuat fitur waktu dan menggabungkan fitur transaksi
model_dataset = (
    valid_orders
    .join(item_features, "order_id", "inner")
    .withColumn("purchase_month", month("purchase_time"))
    .withColumn("purchase_dayofweek", dayofweek("purchase_time"))
    .withColumn("purchase_hour", hour("purchase_time"))
    .withColumn(
        "estimated_delivery_days",
        datediff(
            col("estimated_delivery"),
            col("purchase_time")
        )
    )
    .select(
        "order_id",
        "total_price",
        "total_freight",
        "item_count",
        "seller_count",
        "category_count",
        "avg_product_weight",
        "same_state_ratio",
        "customer_state",
        "purchase_month",
        "purchase_dayofweek",
        "purchase_hour",
        "estimated_delivery_days",
        "is_late"
    )
)

# 7. Menyimpan hasil preprocessing ke HDFS
OUTPUT = "hdfs://olist-namenode:9000/olist/processed/model_dataset"

model_dataset.write.mode("overwrite").parquet(OUTPUT)

# 8. Evaluasi hasil preprocessing
print("\n========== PREPROCESSING SUMMARY ==========")
print("Total rows:", model_dataset.count())
print("Total columns:", len(model_dataset.columns))

print("\n========== TARGET DISTRIBUTION ==========")
model_dataset.groupBy("is_late").count().orderBy("is_late").show()

print("\n========== FINAL SCHEMA ==========")
model_dataset.printSchema()

print("\n========== DATA SAMPLE ==========")
model_dataset.show(5, truncate=False)

spark.stop()