
import csv
import os
import time

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, lit

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Imputer,
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
    StandardScaler
)
from pyspark.ml.classification import LogisticRegression

# ============================================================
# 1. CONFIGURATION
# ============================================================

DATA_PATH = (
    "hdfs://olist-namenode:9000/"
    "olist/processed/model_dataset"
)

# Folder output lokal (di-mount dari host oleh docker-compose)
LOCAL_OUTPUT_DIR = "/opt/spark-outputs/analysis"
CSV_PATH = os.path.join(LOCAL_OUTPUT_DIR, "scalability_benchmark.csv")

# Split identik dengan seluruh skrip pemodelan (04, 05, 06, 07)
TRAIN_RATIO = 0.64
VALIDATION_RATIO = 0.16
TEST_RATIO = 0.20
RANDOM_SEED = 42

# Eksperimen penggandaan data latih
SCALES = [1, 5, 10]

WIDTH = 78


def print_header(title):
    print("\n" + "=" * WIDTH)
    print(title.center(WIDTH))
    print("=" * WIDTH)


def print_section(number, title):
    print("\n" + "-" * WIDTH)
    print(f"[{number}] {title}")
    print("-" * WIDTH)


# ============================================================
# 2. SPARK SESSION (MODE KLASTER)
# ============================================================

spark = (
    SparkSession.builder
    .appName("Olist-Scalability-Benchmark")
    .master("spark://olist-spark-master:7077")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

print_header("SCALABILITY BENCHMARK - 1x / 5x / 10x")


# ============================================================
# 3. STAGE 1: READ HDFS
# ============================================================

print_section("01", "STAGE 1: READ DATASET FROM HDFS")

t_read_start = time.time()

df = spark.read.parquet(DATA_PATH)

total_rows = df.count()

read_seconds = time.time() - t_read_start

print("Total rows      :", f"{total_rows:,}")
print("Read HDFS (sec) :", round(read_seconds, 3))


# ============================================================
# 4. SPLIT DATA (64:16:20, seed=42)
# ============================================================

print_section("02", "SPLIT DATASET 64:16:20 (SEED=42)")

train_split, validation_data, test_data = df.randomSplit(
    [TRAIN_RATIO, VALIDATION_RATIO, TEST_RATIO],
    seed=RANDOM_SEED
)

# Cache pada hasil split (bukan turunannya) agar seluruh
# eksperimen 1x/5x/10x membaca dari cache yang sama.
train_split = train_split.cache()
test_data = test_data.cache()

train_rows = train_split.count()
test_rows = test_data.count()

print("Training rows :", f"{train_rows:,}")
print("Testing rows  :", f"{test_rows:,}")


# ============================================================
# 5. CLASS WEIGHT (IDENTIK DENGAN 05 & 06)
# ============================================================

print_section("03", "CLASS WEIGHT")

class_counts = {
    row["is_late"]: row["count"]
    for row in train_split.groupBy("is_late").count().collect()
}

negative_count = class_counts.get(0, 0)
positive_count = class_counts.get(1, 0)

if negative_count == 0 or positive_count == 0:
    raise ValueError("Training data harus memiliki kedua kelas.")

positive_weight = negative_count / positive_count

train_data = train_split.withColumn(
    "class_weight",
    when(col("is_late") == 1, lit(positive_weight))
    .otherwise(lit(1.0))
)

print("Late class weight:", round(positive_weight, 4))


# ============================================================
# 6. FEATURE ENGINEERING (IDENTIK DENGAN 05 & 06)
# ============================================================

print_section("04", "FEATURE PIPELINE")

numeric_cols = [
    "total_price",
    "total_freight",
    "item_count",
    "seller_count",
    "category_count",
    "avg_product_weight",
    "same_state_ratio",
    "purchase_month",
    "purchase_dayofweek",
    "purchase_hour",
    "estimated_delivery_days"
]

imputed_cols = [f"{name}_imputed" for name in numeric_cols]

imputer = Imputer(
    inputCols=numeric_cols,
    outputCols=imputed_cols,
    strategy="median"
)

state_indexer = StringIndexer(
    inputCol="customer_state",
    outputCol="customer_state_index",
    handleInvalid="keep"
)

encoder = OneHotEncoder(
    inputCols=["customer_state_index"],
    outputCols=["customer_state_vector"],
    handleInvalid="keep"
)

assembler = VectorAssembler(
    inputCols=imputed_cols + ["customer_state_vector"],
    outputCol="unscaled_features",
    handleInvalid="keep"
)

scaler = StandardScaler(
    inputCol="unscaled_features",
    outputCol="features",
    withStd=True,
    withMean=False
)

lr = LogisticRegression(
    labelCol="is_late",
    featuresCol="features",
    weightCol="class_weight",
    maxIter=100,
    regParam=0.01,
    elasticNetParam=0.0
)

pipeline = Pipeline(
    stages=[imputer, state_indexer, encoder, assembler, scaler, lr]
)

print("Stages:", len(pipeline.getStages()))


# ============================================================
# 7. STAGE 2: TRAINING TIME PER SKALA (1x, 5x, 10x)
# ============================================================

print_section("05", "STAGE 2: TRAINING TIME PER SCALE")

benchmark_rows = []
model_1x = None

for scale in SCALES:

    scaled_train = train_data

    for _ in range(scale - 1):
        scaled_train = scaled_train.union(train_data)

    scaled_train = scaled_train.persist()

    # Materialisasi di luar timer agar waktu latih
    # mencerminkan komputasi, bukan pembacaan ulang disk.
    scaled_rows = scaled_train.count()

    t_fit_start = time.time()

    scaled_model = pipeline.fit(scaled_train)

    fit_seconds = time.time() - t_fit_start

    scaled_train.unpersist()

    if scale == 1:
        model_1x = scaled_model

    benchmark_rows.append({
        "scale_multiplier": scale,
        "train_rows": scaled_rows,
        "read_seconds": round(read_seconds, 3),
        "train_seconds": round(fit_seconds, 3)
    })

    print(
        f"Scale {scale:>2}x | rows={scaled_rows:>9,} | "
        f"train_seconds={fit_seconds:>10.3f}"
    )


# ============================================================
# 8. STAGE 3: TRANSFORM / INFERENSI (MODEL 1x)
# ============================================================

print_section("06", "STAGE 3: TRANSFORM / INFERENCE TIME")

t_transform_start = time.time()

inference_rows = model_1x.transform(test_data).count()

transform_seconds = time.time() - t_transform_start

for row in benchmark_rows:
    row["transform_seconds"] = round(transform_seconds, 3)

print("Inference rows     :", f"{inference_rows:,}")
print("Transform (sec)    :", round(transform_seconds, 3))


# ============================================================
# 9. SAVE BENCHMARK TABLE
# ============================================================

print_section("07", "SAVE SCALABILITY BENCHMARK")

os.makedirs(LOCAL_OUTPUT_DIR, exist_ok=True)

fieldnames = [
    "scale_multiplier",
    "train_rows",
    "read_seconds",
    "transform_seconds",
    "train_seconds"
]

with open(CSV_PATH, "w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(benchmark_rows)

print("CSV saved:", CSV_PATH)

print("\nSCALABILITY TABLE")
print(
    f"{'SCALE':>6} {'TRAIN ROWS':>12} "
    f"{'READ (s)':>10} {'TRAIN (s)':>10} {'TRANSFORM (s)':>14}"
)

for row in benchmark_rows:
    print(
        f"{row['scale_multiplier']:>5}x "
        f"{row['train_rows']:>12,} "
        f"{row['read_seconds']:>10.3f} "
        f"{row['train_seconds']:>10.3f} "
        f"{row['transform_seconds']:>14.3f}"
    )


# ============================================================
# 10. CLEAN UP
# ============================================================

train_split.unpersist()
test_data.unpersist()

print_header("SCALABILITY BENCHMARK COMPLETED")

print("Scales tested      :", ", ".join(f"{s}x" for s in SCALES))
print("Read HDFS (sec)    :", round(read_seconds, 3))
print("Transform (sec)    :", round(transform_seconds, 3))
print("Output             :", CSV_PATH)

spark.stop()
