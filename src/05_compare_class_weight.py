
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, lit, sum as spark_sum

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
    .appName("Olist-LR-Class-Weight-Comparison")
    .master("spark://olist-spark-master:7077")
    .config("spark.sql.shuffle.partitions", "4")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

INPUT_PATH = (
    "hdfs://olist-namenode:9000/"
    "olist/processed/model_dataset"
)

BASE_OUTPUT = "hdfs://olist-namenode:9000/olist/results/"

# =====================================================
# 2. LOAD AND SPLIT DATA
# =====================================================

print("\n========== 1. LOAD DATASET ==========")

data = spark.read.parquet(INPUT_PATH)

train_data, test_data = data.randomSplit(
    [0.8, 0.2],
    seed=42
)

print("Total data:", data.count())
print("Training:", train_data.count())
print("Testing:", test_data.count())

# =====================================================
# 3. CALCULATE CLASS WEIGHT
# =====================================================

print("\n========== 2. CLASS DISTRIBUTION ==========")

class_counts = {
    row["is_late"]: row["count"]
    for row in train_data.groupBy("is_late").count().collect()
}

negative_count = class_counts.get(0, 0)
positive_count = class_counts.get(1, 0)

if negative_count == 0 or positive_count == 0:
    raise ValueError("Training data harus memiliki kedua kelas.")

positive_weight = negative_count / positive_count

print("On-time:", negative_count)
print("Late:", positive_count)
print("Positive class weight:", round(positive_weight, 4))

weighted_train = train_data.withColumn(
    "class_weight",
    when(col("is_late") == 1, lit(positive_weight))
    .otherwise(lit(1.0))
)

# =====================================================
# 4. FEATURE ENGINEERING
# =====================================================

print("\n========== 3. FEATURE ENGINEERING ==========")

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

feature_stages = [
    imputer,
    state_indexer,
    encoder,
    assembler,
    scaler
]

# =====================================================
# 5. DEFINE TWO MODELS
# =====================================================

print("\n========== 4. DEFINE MODELS ==========")

lr_baseline = LogisticRegression(
    labelCol="is_late",
    featuresCol="features",
    maxIter=100,
    regParam=0.01,
    elasticNetParam=0.0
)

lr_weighted = LogisticRegression(
    labelCol="is_late",
    featuresCol="features",
    weightCol="class_weight",
    maxIter=100,
    regParam=0.01,
    elasticNetParam=0.0
)

pipeline_baseline = Pipeline(
    stages=feature_stages + [lr_baseline]
)

pipeline_weighted = Pipeline(
    stages=feature_stages + [lr_weighted]
)

# =====================================================
# 6. TRAIN BASELINE MODEL
# =====================================================

print("\n========== 5. TRAIN BASELINE MODEL ==========")

baseline_model = pipeline_baseline.fit(train_data)

print("Baseline training completed.")

# =====================================================
# 7. TRAIN WEIGHTED MODEL
# =====================================================

print("\n========== 6. TRAIN WEIGHTED MODEL ==========")

weighted_model = pipeline_weighted.fit(weighted_train)

print("Weighted training completed.")

# =====================================================
# 8. EVALUATION FUNCTION
# =====================================================

def evaluate_model(model, test, model_name):

    predictions = model.transform(test)

    accuracy_eval = MulticlassClassificationEvaluator(
        labelCol="is_late",
        predictionCol="prediction",
        metricName="accuracy"
    )

    weighted_f1_eval = MulticlassClassificationEvaluator(
        labelCol="is_late",
        predictionCol="prediction",
        metricName="f1"
    )

    auc_eval = BinaryClassificationEvaluator(
        labelCol="is_late",
        rawPredictionCol="rawPrediction",
        metricName="areaUnderROC"
    )

    matrix = predictions.agg(
        spark_sum(
            when(
                (col("is_late") == 1) &
                (col("prediction") == 1.0), 1
            ).otherwise(0)
        ).alias("tp"),

        spark_sum(
            when(
                (col("is_late") == 0) &
                (col("prediction") == 1.0), 1
            ).otherwise(0)
        ).alias("fp"),

        spark_sum(
            when(
                (col("is_late") == 1) &
                (col("prediction") == 0.0), 1
            ).otherwise(0)
        ).alias("fn"),

        spark_sum(
            when(
                (col("is_late") == 0) &
                (col("prediction") == 0.0), 1
            ).otherwise(0)
        ).alias("tn")
    ).first()

    tp = matrix["tp"]
    fp = matrix["fp"]
    fn = matrix["fn"]
    tn = matrix["tn"]

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1_late = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    accuracy = accuracy_eval.evaluate(predictions)
    weighted_f1 = weighted_f1_eval.evaluate(predictions)
    auc = auc_eval.evaluate(predictions)

    print(f"\n========== {model_name} RESULTS ==========")

    print("Accuracy:", round(accuracy, 4))
    print("Weighted F1:", round(weighted_f1, 4))
    print("AUC:", round(auc, 4))

    print("Late Precision:", round(precision, 4))
    print("Late Recall:", round(recall, 4))
    print("Late F1:", round(f1_late, 4))

    print("\nConfusion Matrix:")
    print("True Positive:", tp)
    print("False Positive:", fp)
    print("False Negative:", fn)
    print("True Negative:", tn)

    predictions.groupBy(
        "is_late", "prediction"
    ).count().orderBy(
        "is_late", "prediction"
    ).show()

    return {
        "model": model_name,
        "accuracy": accuracy,
        "weighted_f1": weighted_f1,
        "auc": auc,
        "late_precision": precision,
        "late_recall": recall,
        "late_f1": f1_late
    }, predictions


# =====================================================
# 9. EVALUATE BOTH MODELS
# =====================================================

print("\n========== 7. MODEL EVALUATION ==========")

baseline_metrics, baseline_predictions = evaluate_model(
    baseline_model,
    test_data,
    "BASELINE - WITHOUT CLASS WEIGHT"
)

weighted_metrics, weighted_predictions = evaluate_model(
    weighted_model,
    test_data,
    "WEIGHTED - WITH CLASS WEIGHT"
)

# =====================================================
# 10. COMPARISON
# =====================================================

print("\n========== 8. MODEL COMPARISON ==========")

print(
    f"{'METRIC':<22}"
    f"{'BASELINE':>14}"
    f"{'WEIGHTED':>14}"
)

metrics_to_compare = [
    ("Accuracy", "accuracy"),
    ("Weighted F1", "weighted_f1"),
    ("AUC", "auc"),
    ("Late Precision", "late_precision"),
    ("Late Recall", "late_recall"),
    ("Late F1", "late_f1")
]

for label, key in metrics_to_compare:
    print(
        f"{label:<22}"
        f"{baseline_metrics[key]:>14.4f}"
        f"{weighted_metrics[key]:>14.4f}"
    )

# =====================================================
# 11. SAVE MODELS AND PREDICTIONS
# =====================================================

print("\n========== 9. SAVE EXPERIMENT RESULTS ==========")

baseline_model.write().overwrite().save(
    BASE_OUTPUT + "lr_baseline_model"
)

weighted_model.write().overwrite().save(
    BASE_OUTPUT + "lr_weighted_model"
)

baseline_predictions.select(
    "order_id", "is_late", "prediction", "probability"
).write.mode("overwrite").parquet(
    BASE_OUTPUT + "lr_baseline_predictions"
)

weighted_predictions.select(
    "order_id", "is_late", "prediction", "probability"
).write.mode("overwrite").parquet(
    BASE_OUTPUT + "lr_weighted_predictions"
)

print("Baseline model saved.")
print("Weighted model saved.")
print("Both prediction datasets saved.")

print("\n========== EXPERIMENT COMPLETED ==========")

spark.stop()
