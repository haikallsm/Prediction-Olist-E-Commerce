
from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, lit, sum as spark_sum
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
from pyspark.ml.functions import vector_to_array


# ============================================================
# 1. SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("Olist-Logistic-Regression-Threshold-Tuning")
    .master("spark://olist-spark-master:7077")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

DATA_PATH = "hdfs://olist-namenode:9000/olist/processed/model_dataset"

MODEL_PATH = "hdfs://olist-namenode:9000/olist/results/logistic_regression_12_features_threshold_model"

PREDICTION_PATH = "hdfs://olist-namenode:9000/olist/results/logistic_regression_12_features_threshold_predictions"

# ============================================================
# 2. LOAD DATASET
# ============================================================

print("\n========== LOAD DATASET ==========")

df = spark.read.parquet(DATA_PATH)

df = df.withColumn("is_late", col("is_late").cast("double"))

print("Total data:", df.count())


# ============================================================
# 3. SPLIT DATA: TRAIN, VALIDATION, TEST
# ============================================================

print("\n========== DATA SPLITTING ==========")

train_data, validation_data, test_data = df.randomSplit(
    [0.64, 0.16, 0.20],
    seed=2026
)

train_data = train_data.cache()
validation_data = validation_data.cache()
test_data = test_data.cache()

print("Training data:", train_data.count())
print("Validation data:", validation_data.count())
print("Testing data:", test_data.count())


# ============================================================
# 4. CALCULATE CLASS WEIGHT
# ============================================================

print("\n========== CLASS WEIGHT ==========")

class_counts = {
    row["is_late"]: row["count"]
    for row in train_data.groupBy("is_late").count().collect()
}

negative_count = class_counts.get(0.0, 0)
positive_count = class_counts.get(1.0, 0)

if positive_count == 0 or negative_count == 0:
    raise ValueError("Training data harus memiliki kedua kelas.")

positive_weight = negative_count / positive_count

print("On-time:", negative_count)
print("Late:", positive_count)
print("Late class weight:", round(positive_weight, 5))

train_data = train_data.withColumn(
    "class_weight",
    when(col("is_late") == 1.0, lit(positive_weight))
    .otherwise(lit(1.0))
)


# ============================================================
# 5. DEFINE FEATURES
# ============================================================

numeric_columns = [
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

imputed_columns = [
    column + "_imputed"
    for column in numeric_columns
]

imputer = Imputer(
    inputCols=numeric_columns,
    outputCols=imputed_columns,
    strategy="median"
)

state_indexer = StringIndexer(
    inputCol="customer_state",
    outputCol="customer_state_idx",
    handleInvalid="keep"
)

encoder = OneHotEncoder(
    inputCols=["customer_state_idx"],
    outputCols=["customer_state_encoded"],
    handleInvalid="keep"
)

assembler = VectorAssembler(
    inputCols=imputed_columns + ["customer_state_encoded"],
    outputCol="raw_features",
    handleInvalid="keep"
)

scaler = StandardScaler(
    inputCol="raw_features",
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
    stages=[
        imputer,
        state_indexer,
        encoder,
        assembler,
        scaler,
        lr
    ]
)


# ============================================================
# 6. TRAIN MODEL
# ============================================================

print("\n========== MODEL TRAINING ==========")

model = pipeline.fit(train_data)

print("Model training completed.")


# ============================================================
# 7. GENERATE VALIDATION PROBABILITIES
# ============================================================

print("\n========== VALIDATION PREDICTIONS ==========")

validation_predictions = model.transform(validation_data)

validation_predictions = (
    validation_predictions
    .withColumn(
        "late_probability",
        vector_to_array(col("probability"))[1]
    )
    .select("is_late", "late_probability")
    .cache()
)

print(
    "Validation prediction rows:",
    validation_predictions.count()
)


# ============================================================
# 8. THRESHOLD EVALUATION FUNCTION
# ============================================================

def evaluate_threshold(predictions, threshold):

    evaluated = predictions.withColumn(
        "prediction",
        when(
            col("late_probability") >= threshold,
            1.0
        ).otherwise(0.0)
    )

    result = evaluated.agg(
        spark_sum(
            when(
                (col("is_late") == 1.0) &
                (col("prediction") == 1.0),
                1
            ).otherwise(0)
        ).alias("tp"),

        spark_sum(
            when(
                (col("is_late") == 0.0) &
                (col("prediction") == 1.0),
                1
            ).otherwise(0)
        ).alias("fp"),

        spark_sum(
            when(
                (col("is_late") == 1.0) &
                (col("prediction") == 0.0),
                1
            ).otherwise(0)
        ).alias("fn"),

        spark_sum(
            when(
                (col("is_late") == 0.0) &
                (col("prediction") == 0.0),
                1
            ).otherwise(0)
        ).alias("tn")
    ).first()

    tp = result["tp"] or 0
    fp = result["fp"] or 0
    fn = result["fn"] or 0
    tn = result["tn"] or 0

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "threshold": threshold,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn
    }


# ============================================================
# 9. FIND BEST THRESHOLD USING VALIDATION DATA
# ============================================================

print("\n========== THRESHOLD TUNING ==========")

thresholds = [
    round(x / 100, 2)
    for x in range(10, 91, 5)
]

validation_results = []

for threshold in thresholds:

    metrics = evaluate_threshold(
        validation_predictions,
        threshold
    )

    validation_results.append(metrics)

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {metrics['precision']:.4f} | "
        f"Recall: {metrics['recall']:.4f} | "
        f"F1: {metrics['f1']:.4f}"
    )


best_result = max(
    validation_results,
    key=lambda x: (
        x["f1"],
        x["precision"]
    )
)

best_threshold = best_result["threshold"]

print("\n========== BEST THRESHOLD ==========")

print("Best threshold:", best_threshold)
print("Validation precision:", round(best_result["precision"], 4))
print("Validation recall:", round(best_result["recall"], 4))
print("Validation F1:", round(best_result["f1"], 4))


# ============================================================
# 10. APPLY BEST THRESHOLD TO MODEL
# ============================================================

print("\n========== FINAL TEST EVALUATION ==========")

# Set threshold on the Logistic Regression model
model.stages[-1].setThreshold(float(best_threshold))

test_predictions = model.transform(test_data)

test_predictions = test_predictions.cache()

# Calculate final metrics
test_result = evaluate_threshold(
    test_predictions
    .select(
        "is_late",
        vector_to_array(col("probability"))[1]
        .alias("late_probability")
    ),
    best_threshold
)

tp = test_result["tp"]
fp = test_result["fp"]
fn = test_result["fn"]
tn = test_result["tn"]

precision = test_result["precision"]
recall = test_result["recall"]
f1 = test_result["f1"]

total = tp + fp + fn + tn

accuracy = (tp + tn) / total if total > 0 else 0.0

print("\n========== FINAL METRICS ==========")

print("Threshold:", best_threshold)
print("Accuracy:", round(accuracy, 4))
print("Late Precision:", round(precision, 4))
print("Late Recall:", round(recall, 4))
print("Late F1-score:", round(f1, 4))

print("\nConfusion Matrix:")
print("True Negative (TN):", tn)
print("False Positive (FP):", fp)
print("False Negative (FN):", fn)
print("True Positive (TP):", tp)


# ============================================================
# 11. SAVE MODEL AND PREDICTIONS TO HDFS
# ============================================================

print("\n========== SAVE MODEL ==========")

model.write().overwrite().save(MODEL_PATH)

print("Model saved:", MODEL_PATH)


print("\n========== SAVE PREDICTIONS ==========")

(
    test_predictions
    .select(
        "order_id",
        "is_late",
        "prediction",
        "probability"
    )
    .write
    .mode("overwrite")
    .parquet(PREDICTION_PATH)
)

print("Predictions saved:", PREDICTION_PATH)


# ============================================================
# 12. CLEAN UP
# ============================================================

train_data.unpersist()
validation_data.unpersist()
test_data.unpersist()
validation_predictions.unpersist()
test_predictions.unpersist()

print("\n========== PROCESS COMPLETED ==========")

spark.stop()
