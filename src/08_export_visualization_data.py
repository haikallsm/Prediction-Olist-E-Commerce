import csv
import json
import os
from datetime import datetime

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, avg, round as spark_round

# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = (
    "hdfs://olist-namenode:9000/olist/results/"
    "prediction_analysis"
)

OUTPUT_DIR = "/tmp/olist_visualization_data"

# Folder output lokal (di-mount dari host oleh docker-compose)
LOCAL_ANALYSIS_DIR = "/opt/spark-outputs/analysis"
LOCAL_METRICS_DIR = os.path.join(LOCAL_ANALYSIS_DIR, "metrics")
LOCAL_PREDICTIONS_DIR = "/opt/spark-outputs/predictions"

SUMMARY_PATH = os.path.join(
    LOCAL_PREDICTIONS_DIR, "evaluation_summary.json"
)

# ============================================================
# SPARK SESSION
# ============================================================

spark = (
    SparkSession.builder
    .appName("Olist-Visualization-Data-Export")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


def print_section(number, title):
    print("\n" + "=" * 60)
    print(f"[{number}] {title}")
    print("=" * 60)


def load_json(filename):
    """Membaca file JSON hasil ekspor skrip 05 / 06."""
    file_path = os.path.join(LOCAL_METRICS_DIR, filename)

    with open(file_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def load_scalability_csv():
    """Membaca tabel benchmark hasil ekspor skrip 06b."""
    file_path = os.path.join(
        LOCAL_ANALYSIS_DIR, "scalability_benchmark.csv"
    )

    with open(file_path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    for row in rows:
        row["scale_multiplier"] = int(row["scale_multiplier"])
        row["train_rows"] = int(row["train_rows"])

        for key in (
            "read_seconds",
            "transform_seconds",
            "train_seconds"
        ):
            row[key] = float(row[key])

    return rows


try:
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print_section("01", "LOAD ANALYSIS DATA")

    df = spark.read.parquet(INPUT_PATH)

    total = df.count()
    print(f"Total records: {total:,}")

    # --------------------------------------------------------
    # 02. ACTUAL CLASS DISTRIBUTION
    # --------------------------------------------------------

    print_section("02", "EXPORT ACTUAL DISTRIBUTION")

    actual = (
        df.groupBy("is_late")
        .agg(count("*").alias("total"))
        .orderBy("is_late")
        .toPandas()
    )

    actual["class_label"] = actual["is_late"].map({
        0: "On-time",
        1: "Late"
    })

    actual.to_csv(
        os.path.join(OUTPUT_DIR, "actual_distribution.csv"),
        index=False
    )

    print("Exported: actual_distribution.csv")

    # --------------------------------------------------------
    # 03. PREDICTED CLASS DISTRIBUTION
    # --------------------------------------------------------

    print_section("03", "EXPORT PREDICTED DISTRIBUTION")

    predicted = (
        df.groupBy("prediction")
        .agg(count("*").alias("total"))
        .orderBy("prediction")
        .toPandas()
    )

    predicted["class_label"] = predicted["prediction"].map({
        0.0: "On-time",
        1.0: "Late",
        0: "On-time",
        1: "Late"
    })

    predicted.to_csv(
        os.path.join(OUTPUT_DIR, "predicted_distribution.csv"),
        index=False
    )

    print("Exported: predicted_distribution.csv")

    # --------------------------------------------------------
    # 04. CONFUSION MATRIX
    # --------------------------------------------------------

    print_section("04", "EXPORT CONFUSION MATRIX")

    confusion = (
        df.groupBy("is_late", "prediction")
        .agg(count("*").alias("total"))
        .toPandas()
    )

    confusion_pivot = (
        confusion.pivot(
            index="is_late",
            columns="prediction",
            values="total"
        )
        .reindex(index=[0, 1], columns=[0.0, 1.0], fill_value=0)
        .fillna(0)
        .reset_index()
    )

    confusion_pivot.columns = [
        "actual_class",
        "predicted_on_time",
        "predicted_late"
    ]

    confusion_pivot["actual_class"] = (
        confusion_pivot["actual_class"].map({
            0: "On-time",
            1: "Late"
        })
    )

    confusion_pivot.to_csv(
        os.path.join(OUTPUT_DIR, "confusion_matrix.csv"),
        index=False
    )

    print("Exported: confusion_matrix.csv")

    # --------------------------------------------------------
    # 05. PREDICTION CATEGORIES
    # --------------------------------------------------------

    print_section("05", "EXPORT PREDICTION CATEGORIES")

    categories = (
        df.groupBy("prediction_result")
        .agg(count("*").alias("total"))
        .orderBy("prediction_result")
        .toPandas()
    )

    categories.to_csv(
        os.path.join(OUTPUT_DIR, "prediction_categories.csv"),
        index=False
    )

    print("Exported: prediction_categories.csv")

    # --------------------------------------------------------
    # 06. PROBABILITY ANALYSIS
    # --------------------------------------------------------

    print_section("06", "EXPORT PROBABILITY ANALYSIS")

    probabilities = (
        df.groupBy("prediction_result")
        .agg(
            count("*").alias("total"),
            spark_round(
                avg("late_probability"), 4
            ).alias("average_late_probability")
        )
        .orderBy("prediction_result")
        .toPandas()
    )

    probabilities.to_csv(
        os.path.join(OUTPUT_DIR, "probability_analysis.csv"),
        index=False
    )

    print("Exported: probability_analysis.csv")

    # --------------------------------------------------------
    # 07. BUILD EVALUATION SUMMARY JSON
    # --------------------------------------------------------

    print_section("07", "BUILD EVALUATION SUMMARY JSON")

    comparison = load_json("metrics_comparison.json")
    threshold = load_json("metrics_threshold_tuning.json")
    scalability = load_scalability_csv()

    # Semua skenario dievaluasi pada test set yang sama
    fingerprint_match = (
        comparison["test_fingerprint"]
        == threshold["test_fingerprint"]
    )

    print(
        "Test fingerprint match:",
        "YES" if fingerprint_match else "NO"
    )
    print(
        "Test rows:",
        f"{comparison['test_fingerprint']['rows']:,}"
    )
    print("Scenarios loaded:", len(comparison["scenarios"]) + 1)

    scenarios = {}
    scenarios.update(comparison["scenarios"])
    scenarios.update(threshold["scenarios"])

    summary_payload = {
        "project": "Prediction-Olist-E-Commerce",
        "generated_at": datetime.now().isoformat(
            timespec="seconds"
        ),
        "split": comparison["split"],
        "test_fingerprint": comparison["test_fingerprint"],
        "test_fingerprint_match": fingerprint_match,
        "class_weights": {
            "weighted_comparison":
                comparison["class_weight_positive"],
            "threshold_tuning":
                threshold["class_weight_positive"]
        },
        "scenarios": scenarios,
        "threshold_tuning_validation": {
            "best_threshold": threshold["best_threshold"],
            **threshold["validation_metrics"]
        },
        "scalability": scalability,
        "stage_timing_seconds": {
            "read_hdfs": scalability[0]["read_seconds"],
            "transform_inference":
                scalability[0]["transform_seconds"],
            "train_1x": scalability[0]["train_seconds"],
            "fit_baseline":
                comparison["timing_seconds"]["fit_baseline"],
            "fit_weighted":
                comparison["timing_seconds"]["fit_weighted"],
            "fit_threshold_model":
                threshold["timing_seconds"]["model_fit"]
        },
        "sources": {
            "metrics_comparison":
                os.path.join(
                    LOCAL_METRICS_DIR,
                    "metrics_comparison.json"
                ),
            "metrics_threshold_tuning":
                os.path.join(
                    LOCAL_METRICS_DIR,
                    "metrics_threshold_tuning.json"
                ),
            "scalability_benchmark":
                os.path.join(
                    LOCAL_ANALYSIS_DIR,
                    "scalability_benchmark.csv"
                )
        }
    }

    os.makedirs(LOCAL_PREDICTIONS_DIR, exist_ok=True)

    with open(SUMMARY_PATH, "w", encoding="utf-8") as handle:
        json.dump(summary_payload, handle, indent=2)

    print("Evaluation summary saved:", SUMMARY_PATH)

    print("\nEVALUATION SUMMARY PREVIEW")
    print("-" * 60)

    for name, metrics in scenarios.items():
        print(
            f"{name:<32} "
            f"acc={metrics.get('accuracy', 0):.4f} "
            f"late_f1={metrics.get('late_f1', 0):.4f}"
        )

    for row in scalability:
        print(
            f"scale {row['scale_multiplier']:>2}x "
            f"| rows={row['train_rows']:>9,} "
            f"| train={row['train_seconds']:.3f}s"
        )

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    print_section("08", "EXPORT COMPLETED")

    print(f"Total records analyzed : {total:,}")
    print("Total CSV files        : 5")
    print(f"Container output       : {OUTPUT_DIR}")
    print(f"Evaluation summary     : {SUMMARY_PATH}")

    print("\nAll visualization data exported successfully.")

finally:
    spark.stop()
