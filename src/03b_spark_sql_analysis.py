
import csv
import os

from pyspark.sql import SparkSession

# ============================================================
# 1. SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("Olist-Spark-SQL-Business-Analysis")
    .master("spark://olist-spark-master:7077")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

INPUT_PATH = (
    "hdfs://olist-namenode:9000/"
    "olist/processed/model_dataset"
)

# Folder output yang di-mount dari host (docker-compose: ./outputs)
LOCAL_OUTPUT_DIR = "/opt/spark-outputs/analysis/spark_sql"

WIDTH = 78


def print_header(title):
    print("\n" + "=" * WIDTH)
    print(title.center(WIDTH))
    print("=" * WIDTH)


def print_section(number, title):
    print("\n" + "-" * WIDTH)
    print(f"[{number}] {title}")
    print("-" * WIDTH)


def save_csv(df, filename):
    """Simpan DataFrame ke CSV tunggal (tanpa dependensi pandas)."""
    os.makedirs(LOCAL_OUTPUT_DIR, exist_ok=True)

    file_path = os.path.join(LOCAL_OUTPUT_DIR, filename)
    rows = df.collect()

    with open(file_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(df.columns)
        for row in rows:
            writer.writerow([
                "" if value is None else value
                for value in tuple(row)
            ])

    print(f"  Saved: {file_path} ({len(rows)} rows)")


# ============================================================
# 2. REGISTER CLEAN DATASET AS TEMPORARY VIEW
# ============================================================

print_header("SPARK SQL ANALYSIS - MODEL DATASET")

model_dataset = spark.read.parquet(INPUT_PATH)

model_dataset.createOrReplaceTempView("model_dataset")

total_rows = model_dataset.count()

print("Temporary view : model_dataset")
print("Total rows     :", f"{total_rows:,}")
print("Columns        :", len(model_dataset.columns))

model_dataset.printSchema()


# ============================================================
# 3. QUERY 1 - ANALISIS WILAYAH (TOP 10 CUSTOMER STATE)
# ============================================================

print_section(
    "01",
    "SPARK SQL QUERY 1: TOP 10 WILAYAH BERDASARKAN JUMLAH PESANAN"
)

query1 = """
SELECT
    customer_state,
    COUNT(*) AS total_orders,
    ROUND(AVG(total_freight), 2) AS avg_freight,
    ROUND(AVG(is_late) * 100, 2) AS late_rate
FROM model_dataset
GROUP BY customer_state
ORDER BY total_orders DESC
LIMIT 10
"""

result1 = spark.sql(query1)

print("\nQuery:")
print(query1.strip())

result1.show(truncate=False)

save_csv(result1, "query1_top_states.csv")


# ============================================================
# 4. QUERY 2 - KOMPLEKSITAS PESANAN (SINGLE vs MULTI SELLER)
# ============================================================

print_section(
    "02",
    "SPARK SQL QUERY 2: SINGLE SELLER vs MULTI SELLER"
)

query2 = """
SELECT
    order_complexity,
    COUNT(*) AS total_orders,
    ROUND(AVG(is_late) * 100, 2) AS late_rate,
    ROUND(AVG(estimated_delivery_days), 2)
        AS avg_estimated_delivery_days
FROM (
    SELECT
        CASE
            WHEN seller_count = 1 THEN 'single_seller'
            ELSE 'multi_seller'
        END AS order_complexity,
        is_late,
        estimated_delivery_days
    FROM model_dataset
) AS complexity_labels
GROUP BY order_complexity
ORDER BY order_complexity
"""

result2 = spark.sql(query2)

print("\nQuery:")
print(query2.strip())

result2.show(truncate=False)

save_csv(result2, "query2_single_vs_multi_seller.csv")


# ============================================================
# 5. QUERY 3 - TREN BULANAN & PENGIRIMAN LOKAL vs ANTAR NEGARA BAGIAN
# ============================================================

print_section(
    "03",
    "SPARK SQL QUERY 3: TREN BULANAN - LOCAL vs INTERSTATE"
)

query3 = """
SELECT
    purchase_month,
    COUNT(*) AS total_orders,
    ROUND(
        AVG(CASE WHEN same_state_ratio = 1 THEN is_late END) * 100, 2
    ) AS late_rate_same_state,
    ROUND(
        AVG(CASE WHEN same_state_ratio < 1 THEN is_late END) * 100, 2
    ) AS late_rate_cross_state
FROM model_dataset
GROUP BY purchase_month
ORDER BY purchase_month
"""

result3 = spark.sql(query3)

print("\nQuery:")
print(query3.strip())

result3.show(truncate=False)

save_csv(result3, "query3_monthly_local_vs_interstate.csv")


# ============================================================
# 6. COMPLETION
# ============================================================

print_header("SPARK SQL ANALYSIS COMPLETED")

print("Temporary view          : model_dataset")
print("Queries executed        : 3 (spark.sql)")
print("Local output directory  :", LOCAL_OUTPUT_DIR)
print("Files:")
print("  - query1_top_states.csv")
print("  - query2_single_vs_multi_seller.csv")
print("  - query3_monthly_local_vs_interstate.csv")

spark.stop()
