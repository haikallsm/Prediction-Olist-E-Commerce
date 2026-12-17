
import time

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, lit, count, sum as spark_sum, hash as spark_hash
)

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    Imputer,
    StringIndexer,
    OneHotEncoder,
    VectorAssembler,
    StandardScaler
)
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import (
    MulticlassClassificationEvaluator,
    BinaryClassificationEvaluator
)

# =====================================================
# 1. SPARK SESSION
# =====================================================

spark = (
    SparkSession.builder
    .appName("Olist-Logistic-Regression")
    .master("spark://olist-spark-master:7077")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

INPUT_PATH = (
    "hdfs://olist-namenode:9000/"
    "olist/processed/model_dataset"
)

MODEL_PATH = (
    "hdfs://olist-namenode:9000/"
    "olist/results/logistic_regression_12_features_model"
)

PREDICTION_PATH = (
    "hdfs://olist-namenode:9000/"
    "olist/results/logistic_regression_12_features_predictions"
)

# =====================================================
# KONFIGURASI SPLIT KONSTAN
# Harus identik di seluruh skrip pemodelan
# (04, 05, 06, 06b, 07) agar seluruh tabel metrik
# dievaluasi pada data uji (20%) yang sama persis.
# =====================================================

TRAIN_RATIO = 0.64
VALIDATION_RATIO = 0.16
TEST_RATIO = 0.20
RANDOM_SEED = 42


def print_fingerprint(df, label="TEST"):
    """Mencetak fingerprint data uji sebagai bukti pembagian identik."""
    row = df.agg(
        count(lit(1)).alias("rows"),
        spark_sum(spark_hash(col("order_id"))).alias("checksum")
    ).first()

    print(
        f"{label} FINGERPRINT | rows={row['rows']:,} "
        f"| checksum={row['checksum']}"
    )

    return row

# =====================================================
# 2. LOAD DATASET
# =====================================================

print("\n========== 1. LOAD DATASET ==========")

t_read_start = time.time()

data = spark.read.parquet(INPUT_PATH)

total_rows = data.count()

read_seconds = time.time() - t_read_start

print("Total rows:", total_rows)
print("Read HDFS (seconds):", round(read_seconds, 3))

# =====================================================
# 3. SPLIT DATASET (64:16:20, seed=42)
# =====================================================

print("\n========== 2. SPLIT DATASET ==========")

train_data, validation_data, test_data = data.randomSplit(
    [TRAIN_RATIO, VALIDATION_RATIO, TEST_RATIO],
    seed=RANDOM_SEED
)

train_count = train_data.count()
validation_count = validation_data.count()
test_count = test_data.count()

print("Training data:", train_count)
print("Validation data:", validation_count)
print("Testing data:", test_count)
print("Split ratio: 64:16:20 (seed=42)")

print_fingerprint(test_data, "TEST")

print("\nTraining distribution:")
train_data.groupBy("is_late").count().show()

print("\nTesting distribution:")
test_data.groupBy("is_late").count().show()

# =====================================================
# 4. CLASS WEIGHTING
# =====================================================

print("\n========== 3. CLASS WEIGHTING ==========")

class_counts = {
    row["is_late"]: row["count"]
    for row in train_data.groupBy("is_late").count().collect()
}

negative_count = class_counts.get(0, 0)
positive_count = class_counts.get(1, 0)

if positive_count == 0 or negative_count == 0:
    raise ValueError("Training data harus memiliki kedua kelas.")

positive_weight = negative_count / positive_count

print("On-time count:", negative_count)
print("Late count:", positive_count)
print("Late class weight:", positive_weight)

train_data = train_data.withColumn(
    "class_weight",
    when(col("is_late") == 1, lit(positive_weight))
    .otherwise(lit(1.0))
)

# =====================================================
# 5. FEATURE ENGINEERING
# =====================================================

print("\n========== 4. FEATURE ENGINEERING ==========")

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

imputed_cols = [
    f"{name}_imputed" for name in numeric_cols
]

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

# =====================================================
# 6. LOGISTIC REGRESSION
# =====================================================

print("\n========== 5. LOGISTIC REGRESSION ==========")

lr = LogisticRegression(
    labelCol="is_late",
    featuresCol="features",
    weightCol="class_weight",
    maxIter=100,
    regParam=0.01,
    elasticNetParam=0.0
)

pipeline = Pipeline(stages=[
    imputer,
    state_indexer,
    encoder,
    assembler,
    scaler,
    lr
])

# =====================================================
# 7. MODEL TRAINING
# =====================================================

print("\n========== 6. MODEL TRAINING ==========")

t_fit_start = time.time()

model = pipeline.fit(train_data)

fit_seconds = time.time() - t_fit_start

print("Training completed successfully.")
print("Model fit (seconds):", round(fit_seconds, 3))

# =====================================================
# 8. MODEL PREDICTION
# =====================================================

print("\n========== 7. MODEL PREDICTION ==========")

predictions = model.transform(test_data)

predictions.select(
    "order_id",
    "is_late",
    "prediction",
    "probability"
).show(10, truncate=False)

# =====================================================
# 9. MODEL EVALUATION
# =====================================================

print("\n========== 8. MODEL EVALUATION ==========")

accuracy_eval = MulticlassClassificationEvaluator(
    labelCol="is_late",
    predictionCol="prediction",
    metricName="accuracy"
)

f1_eval = MulticlassClassificationEvaluator(
    labelCol="is_late",
    predictionCol="prediction",
    metricName="f1"
)

precision_eval = MulticlassClassificationEvaluator(
    labelCol="is_late",
    predictionCol="prediction",
    metricName="weightedPrecision"
)

recall_eval = MulticlassClassificationEvaluator(
    labelCol="is_late",
    predictionCol="prediction",
    metricName="weightedRecall"
)

auc_eval = BinaryClassificationEvaluator(
    labelCol="is_late",
    rawPredictionCol="rawPrediction",
    metricName="areaUnderROC"
)

accuracy = accuracy_eval.evaluate(predictions)
f1 = f1_eval.evaluate(predictions)
weighted_precision = precision_eval.evaluate(predictions)
weighted_recall = recall_eval.evaluate(predictions)
auc = auc_eval.evaluate(predictions)

print("Accuracy:", round(accuracy, 4))
print("Weighted Precision:", round(weighted_precision, 4))
print("Weighted Recall:", round(weighted_recall, 4))
print("Weighted F1-score:", round(f1, 4))
print("AUC:", round(auc, 4))

# =====================================================
# 10. CONFUSION MATRIX
# =====================================================

print("\n========== 9. CONFUSION MATRIX ==========")

predictions.groupBy(
    "is_late",
    "prediction"
).count().orderBy(
    "is_late",
    "prediction"
).show()

matrix = predictions.agg(
    spark_sum(
        when(
            (col("is_late") == 1) & (col("prediction") == 1.0),
            1
        ).otherwise(0)
    ).alias("tp"),

    spark_sum(
        when(
            (col("is_late") == 0) & (col("prediction") == 1.0),
            1
        ).otherwise(0)
    ).alias("fp"),

    spark_sum(
        when(
            (col("is_late") == 1) & (col("prediction") == 0.0),
            1
        ).otherwise(0)
    ).alias("fn"),

    spark_sum(
        when(
            (col("is_late") == 0) & (col("prediction") == 0.0),
            1
        ).otherwise(0)
    ).alias("tn")
).first()

tp = matrix["tp"]
fp = matrix["fp"]
fn = matrix["fn"]
tn = matrix["tn"]

late_precision = tp / (tp + fp) if tp + fp else 0.0
late_recall = tp / (tp + fn) if tp + fn else 0.0

late_f1 = (
    2 * late_precision * late_recall
    / (late_precision + late_recall)
    if late_precision + late_recall else 0.0
)

print("True Positive:", tp)
print("False Positive:", fp)
print("False Negative:", fn)
print("True Negative:", tn)

print("Late Precision:", round(late_precision, 4))
print("Late Recall:", round(late_recall, 4))
print("Late F1-score:", round(late_f1, 4))

# =====================================================
# 11. SAVE MODEL AND PREDICTIONS
# =====================================================

print("\n========== 10. SAVE MODEL ==========")

model.write().overwrite().save(MODEL_PATH)

predictions.select(
    "order_id",
    "is_late",
    "prediction",
    "probability"
).write.mode("overwrite").parquet(PREDICTION_PATH)

print("Model saved:", MODEL_PATH)
print("Predictions saved:", PREDICTION_PATH)

print("\n========== TIMING SUMMARY ==========")

print("Read HDFS (seconds)   :", round(read_seconds, 3))
print("Model fit (seconds)   :", round(fit_seconds, 3))
print("Split ratio           : 64:16:20 (seed=42)")

print("\n========== TRAINING COMPLETED ==========")

spark.stop()
