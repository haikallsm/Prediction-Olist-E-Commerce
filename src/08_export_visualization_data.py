import os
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
    # COMPLETION
    # --------------------------------------------------------

    print_section("07", "EXPORT COMPLETED")

    print(f"Total records analyzed : {total:,}")
    print("Total CSV files        : 5")
    print(f"Container output       : {OUTPUT_DIR}")

    print("\nAll visualization data exported successfully.")

finally:
    spark.stop()
