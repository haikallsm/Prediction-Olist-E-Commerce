
import json
import os

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, count, avg, lit, round as spark_round,
    sum as spark_sum, hash as spark_hash
)
from pyspark.ml.functions import vector_to_array

# ============================================================
# CONFIGURATION
# ============================================================

PREDICTION_PATH = (
    "hdfs://olist-namenode:9000/olist/results/"
    "logistic_regression_12_features_threshold_predictions"
)

OUTPUT_PATH = (
    "hdfs://olist-namenode:9000/olist/results/"
    "prediction_analysis"
)

# Ekspor JSON prediksi
HDFS_JSON_PATH = (
    "hdfs://olist-namenode:9000/olist/results/predictions_json"
)

# Folder output lokal (di-mount dari host oleh docker-compose)
LOCAL_PREDICTIONS_PATH = (
    "/opt/spark-outputs/predictions/predictions.json"
)

# ============================================================
# DISPLAY HELPERS
# ============================================================

WIDTH = 68


def print_header(title):
    print("\n" + "=" * WIDTH)
    print(title.center(WIDTH))
    print("=" * WIDTH)


def print_section(number, title):
    print("\n" + "-" * WIDTH)
    print(f"[{number}] {title}")
    print("-" * WIDTH)


def print_metric(label, value):
    print(f"  {label:<32}: {value}")


def print_table(df, title=None, rows=20):
    if title:
        print(f"\n{title}")
    df.show(rows, truncate=False)


# ============================================================
# 1. SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("Olist-Prediction-Analysis")
    .getOrCreate()
)

# Reduce Spark log noise in terminal
spark.sparkContext.setLogLevel("ERROR")

try:
    print_header("OLIST - PREDICTION ANALYSIS")

    # ========================================================
    # 2. LOAD PREDICTIONS
    # ========================================================

    print_section("01", "LOAD PREDICTIONS")

    df = spark.read.parquet(PREDICTION_PATH)

    total_predictions = df.count()

    print_metric("Total predictions", f"{total_predictions:,}")
    print_metric("Source", "HDFS Parquet")

    # ========================================================
    # 3. ACTUAL CLASS DISTRIBUTION
    # ========================================================

    print_section("02", "ACTUAL CLASS DISTRIBUTION")

    actual_distribution = (
        df.groupBy("is_late")
        .count()
        .orderBy("is_late")
    )

    print_table(actual_distribution)

    # ========================================================
    # 4. PREDICTED CLASS DISTRIBUTION
    # ========================================================

    print_section("03", "PREDICTED CLASS DISTRIBUTION")

    predicted_distribution = (
        df.groupBy("prediction")
        .count()
        .orderBy("prediction")
    )

    print_table(predicted_distribution)

    # ========================================================
    # 5. CONFUSION MATRIX
    # ========================================================

    print_section("04", "CONFUSION MATRIX")

    confusion_matrix = (
        df.groupBy("is_late", "prediction")
        .count()
        .orderBy("is_late", "prediction")
    )

    print("  Actual label : 0 = On-time | 1 = Late")
    print("  Prediction   : 0 = On-time | 1 = Late")

    print_table(confusion_matrix)

    # ========================================================
    # 6. PREDICTION CATEGORIES
    # ========================================================

    print_section("05", "PREDICTION CATEGORIES")

    analysis_df = df.withColumn(
        "prediction_result",
        when(
            (col("is_late") == 1) & (col("prediction") == 1),
            "True Positive"
        ).when(
            (col("is_late") == 0) & (col("prediction") == 1),
            "False Positive"
        ).when(
            (col("is_late") == 1) & (col("prediction") == 0),
            "False Negative"
        ).otherwise("True Negative")
    )

    category_order = (
        when(col("prediction_result") == "True Positive", 1)
        .when(col("prediction_result") == "True Negative", 2)
        .when(col("prediction_result") == "False Positive", 3)
        .otherwise(4)
    )

    category_distribution = (
        analysis_df.groupBy("prediction_result")
        .agg(count("*").alias("total"))
        .orderBy(
            when(col("prediction_result") == "True Positive", 1)
            .when(col("prediction_result") == "True Negative", 2)
            .when(col("prediction_result") == "False Positive", 3)
            .otherwise(4)
        )
    )

    print_table(category_distribution)

    # ========================================================
    # 7. PROBABILITY ANALYSIS
    # ========================================================

    print_section("06", "PROBABILITY ANALYSIS")

    analysis_df = analysis_df.withColumn(
        "late_probability",
        vector_to_array(col("probability"))[1]
    )

    probability_analysis = (
        analysis_df.groupBy("prediction_result")
        .agg(
            count("*").alias("total"),
            spark_round(
                avg("late_probability"), 4
            ).alias("average_late_probability")
        )
        .orderBy(
            when(col("prediction_result") == "True Positive", 1)
            .when(col("prediction_result") == "True Negative", 2)
            .when(col("prediction_result") == "False Positive", 3)
            .otherwise(4)
        )
    )

    print_table(probability_analysis)

    # ========================================================
    # 8. ERROR ANALYSIS
    # ========================================================

    print_section("07", "ERROR ANALYSIS")

    errors = analysis_df.filter(
        col("is_late") != col("prediction")
    )

    total_errors = errors.count()
    correct_predictions = total_predictions - total_errors

    error_distribution = (
        errors.groupBy("prediction_result")
        .agg(count("*").alias("total"))
        .orderBy("prediction_result")
    )

    print_metric("Total predictions", f"{total_predictions:,}")
    print_metric("Correct predictions", f"{correct_predictions:,}")
    print_metric("Incorrect predictions", f"{total_errors:,}")

    if total_predictions > 0:
        error_rate = total_errors / total_predictions * 100
        accuracy = correct_predictions / total_predictions * 100

        print_metric("Observed accuracy", f"{accuracy:.2f}%")
        print_metric("Error rate", f"{error_rate:.2f}%")

    print_table(error_distribution, "Error distribution")

    # ========================================================
    # 9. SAVE ANALYSIS
    # ========================================================

    print_section("08", "SAVE ANALYSIS")

    analysis_df.write \
        .mode("overwrite") \
        .parquet(OUTPUT_PATH)

    print_metric("Status", "SUCCESS")
    print_metric("Output format", "Parquet")
    print_metric("HDFS location", OUTPUT_PATH)

    # ========================================================
    # 9. EXPORT PREDICTIONS TO JSON (HDFS + LOKAL)
    # ========================================================

    print_section("09", "EXPORT PREDICTIONS TO JSON")

    export_df = (
        df.withColumn(
            "late_probability",
            vector_to_array(col("probability"))[1]
        )
        .select(
            "order_id",
            "customer_state",
            "estimated_delivery_days",
            "is_late",
            "prediction",
            "late_probability"
        )
        .withColumn("is_late", col("is_late").cast("int"))
        .withColumn("prediction", col("prediction").cast("int"))
    )

    export_count = export_df.count()

    # (a) JSON di HDFS - format JSON-Lines native Spark
    export_df.write.mode("overwrite").json(HDFS_JSON_PATH)

    print_metric("HDFS JSON location", HDFS_JSON_PATH)
    print_metric("HDFS JSON rows", f"{export_count:,}")

    # (b) JSON array di lokal - siap untuk mongoimport --jsonArray
    os.makedirs(
        os.path.dirname(LOCAL_PREDICTIONS_PATH),
        exist_ok=True
    )

    json_rows = [
        json.loads(line)
        for line in export_df.toJSON().collect()
    ]

    with open(
        LOCAL_PREDICTIONS_PATH, "w", encoding="utf-8"
    ) as handle:
        json.dump(json_rows, handle, indent=2)

    print_metric("Local JSON location", LOCAL_PREDICTIONS_PATH)
    print_metric("Local JSON format", "JSON array")
    print_metric("Local JSON rows", f"{len(json_rows):,}")

    # Fingerprint sebagai bukti data uji yang sama dengan 04/05/06
    fingerprint = export_df.agg(
        count(lit(1)).alias("rows"),
        spark_sum(spark_hash(col("order_id"))).alias("checksum")
    ).first()

    print_metric(
        "PREDICTION FINGERPRINT",
        f"rows={fingerprint['rows']:,} "
        f"| checksum={fingerprint['checksum']}"
    )

    # ========================================================
    # COMPLETION
    # ========================================================

    print_header("ANALYSIS COMPLETED SUCCESSFULLY")

    print_metric("Total records analyzed", f"{total_predictions:,}")
    print_metric("Correct predictions", f"{correct_predictions:,}")
    print_metric("Incorrect predictions", f"{total_errors:,}")
    print_metric("Saved to HDFS", "YES")
    print_metric("Predictions JSON (HDFS)", HDFS_JSON_PATH)
    print_metric("Predictions JSON (local)", LOCAL_PREDICTIONS_PATH)

finally:
    spark.stop()
