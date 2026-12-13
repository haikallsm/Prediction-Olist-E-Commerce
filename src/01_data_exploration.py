
from pyspark.sql import SparkSession

# 1. Membuat Spark Session
spark = (
    SparkSession.builder
    .appName("Olist-Data-Exploration")
    .master("spark://olist-spark-master:7077")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# 2. Lokasi dataset di HDFS
HDFS_PATH = "hdfs://olist-namenode:9000/olist/raw/"

# 3. Membaca lima dataset
datasets = {
    "orders": "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv"
}

dataframes = {}

for name, filename in datasets.items():
    path = HDFS_PATH + filename

    df = (
        spark.read
        .option("header", True)
        .option("inferSchema", True)
        .csv(path)
    )

    dataframes[name] = df

# 4. Menampilkan ringkasan jumlah data
print("\n========== DATASET SUMMARY ==========")

for name, df in dataframes.items():
    print(f"{name}: {df.count()} rows, {len(df.columns)} columns")

# 5. Memeriksa skema dataset orders
print("\n========== ORDERS SCHEMA ==========")
dataframes["orders"].printSchema()

# 6. Menampilkan 5 baris pertama
print("\n========== ORDERS SAMPLE ==========")
dataframes["orders"].show(5, truncate=False)

spark.stop()
