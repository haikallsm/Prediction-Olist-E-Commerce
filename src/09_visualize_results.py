from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "outputs" / "analysis" / "visualization_data"
OUTPUT_DIR = BASE_DIR / "outputs" / "analysis" / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Tampilan grafik
plt.rcParams.update({
    "figure.figsize": (9, 6),
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def print_section(number, title):
    print("\n" + "=" * 60)
    print(f"[{number}] {title}")
    print("=" * 60)


def load_csv(filename):
    file_path = INPUT_DIR / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"File tidak ditemukan: {file_path}"
        )

    return pd.read_csv(file_path)


def save_chart(filename):
    output_path = OUTPUT_DIR / filename

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight")
    plt.close()

    print(f"Berhasil dibuat: {filename}")


# ============================================================
# 3. LOAD DATA
# ============================================================

print_section("01", "LOAD VISUALIZATION DATA")

actual_df = load_csv("actual_distribution.csv")
predicted_df = load_csv("predicted_distribution.csv")
confusion_df = load_csv("confusion_matrix.csv")
categories_df = load_csv("prediction_categories.csv")
probability_df = load_csv("probability_analysis.csv")

print(f"Actual distribution    : {len(actual_df)} baris")
print(f"Predicted distribution : {len(predicted_df)} baris")
print(f"Confusion matrix       : {len(confusion_df)} baris")
print(f"Prediction categories : {len(categories_df)} baris")
print(f"Probability analysis   : {len(probability_df)} baris")


# ============================================================
# 4. ACTUAL CLASS DISTRIBUTION
# ============================================================

print_section("02", "ACTUAL CLASS DISTRIBUTION")

actual_df["class_label"] = actual_df["class_label"].replace({
    "On-time": "Tepat Waktu",
    "Late": "Terlambat"
})

actual_df = actual_df.sort_values("is_late")

labels = actual_df["class_label"].tolist()
values = actual_df["total"].tolist()

plt.figure()

bars = plt.bar(
    labels,
    values,
    width=0.55,
    color=["#4C9F70", "#D96C5F"]
)

plt.title("Distribusi Kelas Aktual Pesanan")
plt.xlabel("Status Pengiriman")
plt.ylabel("Jumlah Pesanan")
plt.grid(axis="y", alpha=0.25)

for bar, value in zip(bars, values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:,}",
        ha="center",
        va="bottom",
        fontweight="bold"
    )

save_chart("01_actual_distribution.png")


# ============================================================
# 5. PREDICTED CLASS DISTRIBUTION
# ============================================================

print_section("03", "PREDICTED CLASS DISTRIBUTION")

predicted_df["class_label"] = predicted_df["class_label"].replace({
    "On-time": "Tepat Waktu",
    "Late": "Terlambat"
})

predicted_df = predicted_df.sort_values("prediction")

labels = predicted_df["class_label"].tolist()
values = predicted_df["total"].tolist()

plt.figure()

bars = plt.bar(
    labels,
    values,
    width=0.55,
    color=["#4C9F70", "#D96C5F"]
)

plt.title("Distribusi Kelas Hasil Prediksi")
plt.xlabel("Status Prediksi")
plt.ylabel("Jumlah Pesanan")
plt.grid(axis="y", alpha=0.25)

for bar, value in zip(bars, values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{value:,}",
        ha="center",
        va="bottom",
        fontweight="bold"
    )

save_chart("02_predicted_distribution.png")


# ============================================================
# 6. CONFUSION MATRIX
# ============================================================

print_section("04", "CONFUSION MATRIX")

confusion_df = confusion_df.set_index("actual_class")

matrix = confusion_df[
    ["predicted_on_time", "predicted_late"]
].to_numpy(dtype=int)

fig, ax = plt.subplots(figsize=(8, 6))

image = ax.imshow(
    matrix,
    cmap="Blues",
    interpolation="nearest"
)

ax.set_title("Confusion Matrix Model Logistic Regression")
ax.set_xlabel("Hasil Prediksi")
ax.set_ylabel("Kelas Aktual")

ax.set_xticks([0, 1])
ax.set_xticklabels(["Tepat Waktu", "Terlambat"])

ax.set_yticks([0, 1])
ax.set_yticklabels(["Tepat Waktu", "Terlambat"])

threshold = matrix.max() / 2

for row in range(matrix.shape[0]):
    for column in range(matrix.shape[1]):
        value = matrix[row, column]

        ax.text(
            column,
            row,
            f"{value:,}",
            ha="center",
            va="center",
            fontsize=13,
            fontweight="bold",
            color="white" if value > threshold else "black"
        )

fig.colorbar(image, ax=ax, label="Jumlah Pesanan")

save_chart("03_confusion_matrix.png")


# ============================================================
# 7. PREDICTION CATEGORIES
# ============================================================

print_section("05", "PREDICTION CATEGORIES")

category_labels = {
    "True Positive": "True Positive",
    "True Negative": "True Negative",
    "False Positive": "False Positive",
    "False Negative": "False Negative"
}

categories_df["category_label"] = (
    categories_df["prediction_result"]
    .map(category_labels)
    .fillna(categories_df["prediction_result"])
)

categories_df = categories_df.sort_values(
    "total",
    ascending=True
)

plt.figure(figsize=(9, 6))

bars = plt.barh(
    categories_df["category_label"],
    categories_df["total"],
    color=["#D96C5F", "#E5B75C", "#4C9F70", "#5687B8"]
)

plt.title("Distribusi Kategori Hasil Prediksi")
plt.xlabel("Jumlah Pesanan")
plt.ylabel("Kategori Prediksi")
plt.grid(axis="x", alpha=0.25)

for bar, value in zip(bars, categories_df["total"]):
    plt.text(
        bar.get_width(),
        bar.get_y() + bar.get_height() / 2,
        f" {value:,}",
        va="center",
        fontweight="bold"
    )

save_chart("04_prediction_categories.png")


# ============================================================
# 8. PROBABILITY ANALYSIS
# ============================================================

print_section("06", "PROBABILITY ANALYSIS")

probability_df["category_label"] = (
    probability_df["prediction_result"]
    .map(category_labels)
    .fillna(probability_df["prediction_result"])
)

probability_df = probability_df.sort_values(
    "average_late_probability",
    ascending=True
)

plt.figure(figsize=(9, 6))

bars = plt.barh(
    probability_df["category_label"],
    probability_df["average_late_probability"] * 100,
    color="#5687B8"
)

plt.title("Rata-rata Probabilitas Keterlambatan")
plt.xlabel("Rata-rata Probabilitas Keterlambatan (%)")
plt.ylabel("Kategori Prediksi")
plt.xlim(0, 100)
plt.grid(axis="x", alpha=0.25)

for bar, value in zip(
    bars,
    probability_df["average_late_probability"] * 100
):
    plt.text(
        bar.get_width(),
        bar.get_y() + bar.get_height() / 2,
        f" {value:.2f}%",
        va="center",
        fontweight="bold"
    )

save_chart("05_probability_analysis.png")


# ============================================================
# 9. COMPLETION
# ============================================================

print_section("07", "VISUALIZATION COMPLETED")

print("Total grafik berhasil dibuat : 5")
print(f"Lokasi output                : {OUTPUT_DIR}")

print("\nDaftar file:")

for file_path in sorted(OUTPUT_DIR.glob("*.png")):
    print(f"- {file_path.name}")

print("\nSemua visualisasi berhasil dibuat.")