# Analisis dan Prediksi Keterlambatan Pengiriman Pesanan E-Commerce Menggunakan Logistic Regression dan Apache Spark MLlib

## Deskripsi Proyek

Proyek ini merupakan implementasi Big Data Analytics dan Machine Learning untuk menganalisis serta memprediksi keterlambatan pengiriman pesanan e-commerce menggunakan dataset Brazilian E-Commerce Public Dataset by Olist.

Penelitian ini menggunakan algoritma **Logistic Regression** dari Apache Spark MLlib untuk mengklasifikasikan pesanan ke dalam dua kategori:

- **On-time:** Pesanan dikirim tepat waktu atau sebelum estimasi pengiriman.
- **Late:** Pesanan diterima setelah tanggal estimasi pengiriman.

Pemrosesan data dilakukan secara terdistribusi menggunakan Apache Spark dengan Hadoop HDFS sebagai distributed storage.

### Tujuan Penelitian

1. Melakukan eksplorasi dan analisis karakteristik transaksi e-commerce.
2. Mengidentifikasi distribusi status pesanan dan keterlambatan pengiriman.
3. Membangun model Logistic Regression untuk memprediksi keterlambatan pengiriman.
4. Mengevaluasi pengaruh Class Weight terhadap kemampuan model dalam mendeteksi kelas keterlambatan.
5. Melakukan Threshold Tuning untuk memperoleh keseimbangan Precision dan Recall kelas terlambat.
6. Menyajikan hasil eksperimen melalui visualisasi.

## Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman |
| Apache Spark 3.5.6 | Distributed Data Processing |
| Spark MLlib | Machine Learning |
| Hadoop HDFS 3.4.3 | Distributed Storage |
| Docker & Docker Compose | Containerization |
| NumPy | Komputasi numerik |
| Pandas | Pengolahan dan ekspor data |
| Matplotlib | Visualisasi hasil eksperimen |
| Logistic Regression | Algoritma klasifikasi |

## Dataset

Dataset yang digunakan adalah **Brazilian E-Commerce Public Dataset by Olist**.

Dataset terdiri dari lima file CSV:

| Dataset | Deskripsi |
|---|---|
| `olist_orders_dataset.csv` | Informasi pesanan |
| `olist_customers_dataset.csv` | Informasi pelanggan |
| `olist_order_items_dataset.csv` | Detail item pesanan |
| `olist_products_dataset.csv` | Informasi produk |
| `olist_sellers_dataset.csv` | Informasi penjual |

Kelima dataset disimpan dalam direktori `data/raw/`.

## Struktur Direktori

```text
Prediction-Olist-E-Commerce/
│
├── article/
│   └── ...
│
├── config/
│   └── hadoop/
│       ├── core-site.xml
│       └── hdfs-site.xml
│
├── data/
│   ├── raw/
│   │   ├── olist_customers_dataset.csv
│   │   ├── olist_order_items_dataset.csv
│   │   ├── olist_orders_dataset.csv
│   │   ├── olist_products_dataset.csv
│   │   └── olist_sellers_dataset.csv
│   │
│   └── processed/
│
├── outputs/
│   ├── analysis/
│   ├── metrics/
│   ├── models/
│   └── predictions/
│
├── scripts/
│
├── src/
│   ├── 01_data_exploration.py
│   ├── 02_data_understanding.py
│   ├── 02b_eda.ipynb
│   ├── 03_prepare_dataset.py
│   ├── 04_train_logistic_regression.py
│   ├── 05_compare_class_weight.py
│   ├── 06_threshold_tuning.py
│   ├── 07_prediction_analysis.py
│   ├── 08_export_visualization_data.py
│   └── 09_visualize_results.py
│
├── docker-compose.yml
├── requirements.txt
├── .gitignore
└── README.md
```

## Persyaratan Sistem

Sebelum menjalankan proyek, pastikan perangkat sudah memiliki:

- Windows 10/11 atau sistem operasi yang mendukung Docker.
- Docker Desktop.
- Docker Compose.
- Git.
- Python 3.
- Koneksi internet untuk instalasi dependency.

Pastikan Docker Desktop sudah berjalan sebelum menjalankan perintah Docker Compose.

## Instalasi dan Persiapan

### 1. Clone Repository

```bash
git clone <URL_REPOSITORY>
```

Masuk ke direktori proyek:

```bash
cd Prediction-Olist-E-Commerce
```

### 2. Instalasi Dependency Python

```bash
python -m pip install -r requirements.txt
```

Dependency yang digunakan:

```text
pyspark==3.5.6
numpy==1.24.4
pandas==2.0.3
matplotlib==3.11.2
```

### 3. Menjalankan Docker Compose

Jalankan seluruh service:

```bash
docker compose up -d
```

Periksa status container:

```bash
docker compose ps
```

Service yang digunakan:

| Service | Fungsi | Port |
|---|---|---|
| namenode | Hadoop NameNode | 9870 |
| datanode | Hadoop DataNode | 9864 |
| spark-master | Spark Master | 8080 |
| spark-worker | Spark Worker | 8081 |

Dashboard dapat diakses melalui browser:

- Hadoop NameNode: http://localhost:9870
- Hadoop DataNode: http://localhost:9864
- Spark Master: http://localhost:8080
- Spark Worker: http://localhost:8081

## Alur Eksperimen

Eksperimen dijalankan bertahap dalam **dua lingkungan** yang berbeda:

| Lingkungan | Tahap | Alasan |
|---|---|---|
| **Apache Spark + HDFS (Docker)** | Step 1, 2, 3–8 | Pemrosesan data terdistribusi — inti mata kuliah Big Data |
| **Lokal (Python + Pandas + Matplotlib)** | Step 2b (EDA), Step 9 (visualisasi) | EDA membutuhkan grafik inline dan iterasi cepat; `spark-submit` hanya mencetak teks ke console sehingga tidak menghasilkan visualisasi |

**Catatan urutan:** Step 1 dan 2 hanya menampilkan hasil ke console (tidak menyimpan file), sehingga **Step 2b tidak bergantung padanya**. EDA membaca langsung dari `data/raw/` — file CSV yang sama dengan yang di-upload ke HDFS — sehingga hasilnya konsisten. Step 2b dapat dijalankan kapan saja, bahkan sebelum Docker dinyalakan.

### Step 1 — Data Exploration

Tahap pertama bertujuan untuk mengeksplorasi lima dataset CSV yang digunakan dalam penelitian.

**1. Membuat direktori HDFS**

```bash
docker compose exec namenode hdfs dfs -mkdir -p /olist/raw
docker compose exec namenode hdfs dfs -mkdir -p /olist/processed
docker compose exec namenode hdfs dfs -mkdir -p /olist/results
```

**2. Upload dataset ke HDFS**

```bash
docker compose exec namenode sh -c "hdfs dfs -put -f /data/raw/*.csv /olist/raw/"
```

**3. Menjalankan Data Exploration**

```bash
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://olist-spark-master:7077 /opt/spark-apps/01_data_exploration.py
```

Tahap ini menghasilkan informasi mengenai jumlah data, struktur kolom, schema, dan sampel data.

### Step 2 — Data Understanding dan Exploratory Data Analysis

Tahap ini melakukan tiga analisis awal:

1. Distribusi status pesanan berdasarkan `order_status`.
2. Kelengkapan timestamp pengiriman.
3. Distribusi keterlambatan berdasarkan perbandingan tanggal aktual dan estimasi pengiriman.

Jalankan:

```bash
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://olist-spark-master:7077 /opt/spark-apps/02_data_understanding.py
```

### Step 2b — EDA dan Analisis Korelasi

Tahap ini melengkapi data understanding dengan Exploratory Data Analysis menggunakan **Pandas secara lokal** (tidak membutuhkan Docker/HDFS), membaca langsung dari `data/raw/`. Seluruh analisis tersaji dalam **notebook Jupyter** `src/02b_eda.ipynb`, di mana setiap tahap disertai penjelasan konsep dan cara membaca hasilnya.

> **Mengapa EDA lokal, bukan Spark?** Step 1–2 dan 3–8 berjalan di Spark/HDFS karena memang pemrosesan data terdistribusi. EDA dijalankan secara lokal karena membutuhkan visualisasi (grafik tertanam di notebook) yang tidak bisa dihasilkan oleh `spark-submit`. Keduanya membaca **file CSV yang sama** di `data/raw/`, sehingga angka yang dihasilkan identik — tidak ada data yang "berpindah" antar lingkungan.

Analisis yang dilakukan:

1. **Data quality** lima dataset: ringkasan tabel, missing value per kolom, duplikat kunci utama, integritas join, dan validitas logis timestamp.
2. **Rekonstruksi label dan fitur** — identik dengan `03_prepare_dataset.py`, sehingga analisis mencerminkan dataset model sebenarnya (96.470 baris).
3. **Analisis korelasi** (justifikasi pemilihan fitur): matriks korelasi Pearson, korelasi tiap fitur terhadap `is_late`, serta Cramer's V untuk fitur kategorikal `customer_state`.
4. **Analisis univariat**: statistik deskriptif dan outlier IQR, distribusi fitur numerik, late rate per bulan, distribusi status pesanan, dan frekuensi kategori produk.

Instalasi dependensi notebook (sekali saja):

```cmd
python -m pip install jupyterlab ipykernel
```

Jalankan:

```cmd
jupyter lab src\02b_eda.ipynb
```

Lalu pilih **Run → Run All Cells**. Notebook ini sudah dieksekusi penuh, sehingga seluruh output dan grafik langsung terlihat tanpa menjalankan ulang.

> **Catatan Windows:** instalasi `jupyterlab` kadang gagal dengan error path
> *"No such file or directory ... Long Path"* karena batas panjang path 260 karakter.
> Solusinya gunakan virtual environment:
>
> ```cmd
> python -m venv --system-site-packages venv
> venv\Scripts\python.exe -m pip install jupyterlab ipykernel
> venv\Scripts\jupyter-lab src\02b_eda.ipynb
> ```

Seluruh hasil (CSV dan grafik PNG) disimpan di `outputs/analysis/eda/`:

```text
outputs/analysis/eda/
├── table_overview.csv
├── missing_values.csv
├── duplicates.csv
├── join_integrity.csv
├── timestamp_validity.csv
├── row_counts.csv
├── correlation_matrix.csv
├── correlation_vs_target.csv
├── feature_summary.csv
├── late_rate_by_state.csv
├── late_rate_by_month.csv
├── order_status_distribution.csv
├── category_top15.csv
├── 01_order_status_distribution.png
├── 02_numeric_distributions.png
├── 03_correlation_heatmap.png
├── 04_correlation_vs_target.png
├── 05_late_rate_by_state.png
├── 06_late_rate_by_month.png
└── 07_category_top15.png
```

### Step 3 — Dataset Preparation dan Preprocessing

Tahap ini melakukan penggabungan dataset berdasarkan karakteristik transaksi, pelanggan, produk, dan penjual.

Proses preprocessing menghasilkan fitur-fitur yang digunakan untuk membangun model Machine Learning.

Jalankan:

```bash
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://olist-spark-master:7077 /opt/spark-apps/03_prepare_dataset.py
```

Jika terjadi masalah permission HDFS:

```bash
docker compose exec namenode hdfs dfs -chmod -R 777 /olist/processed
```

Periksa hasil preprocessing:

```bash
docker compose exec namenode hdfs dfs -ls /olist/processed/
```

**Opsional: Menyalin dataset hasil preprocessing ke Windows**

```bash
docker compose exec namenode hdfs dfs -get -f /olist/processed/model_dataset /tmp/model_dataset
```

```bash
docker compose cp namenode:/tmp/model_dataset data/processed/model_dataset
```

Periksa hasil:

```cmd
dir data\processed\model_dataset
```

### Step 4 — Training Logistic Regression

Tahap ini membangun model Logistic Regression menggunakan Spark MLlib.

Model menggunakan beberapa tahapan preprocessing dan feature engineering, termasuk:

- Missing Value Imputation.
- String Indexing.
- One-Hot Encoding.
- Vector Assembler.
- Standard Scaling.
- Logistic Regression dengan Class Weight.

Sebelum training, pastikan direktori hasil memiliki permission yang sesuai:

```bash
docker compose exec namenode hdfs dfs -chmod 777 /olist/results
```

Jalankan training:

```bash
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://olist-spark-master:7077 /opt/spark-apps/04_train_logistic_regression.py
```

Jika NumPy belum tersedia di Spark Master dan Worker, jalankan:

```bash
docker compose exec -u root spark-master python3 -m pip install numpy==1.24.4
```

```bash
docker compose exec -u root spark-worker python3 -m pip install numpy==1.24.4
```

Periksa hasil training:

```bash
docker compose exec namenode hdfs dfs -ls /olist/results/
```

### Step 5 — Perbandingan Class Weight

Tahap ini membandingkan performa Logistic Regression tanpa Class Weight dan dengan Class Weight.

Tujuannya adalah mengetahui pengaruh pembobotan kelas terhadap kemampuan model dalam mendeteksi pesanan terlambat.

Metrik evaluasi:

- Accuracy.
- Precision kelas terlambat.
- Recall kelas terlambat.
- F1-score kelas terlambat.
- AUC.

Jalankan:

```bash
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://olist-spark-master:7077 /opt/spark-apps/05_compare_class_weight.py
```

### Step 6 — Threshold Tuning

Tahap ini mencari nilai threshold yang lebih sesuai untuk meningkatkan performa deteksi keterlambatan pengiriman.

Pandas perlu tersedia pada Spark Master dan Worker:

```bash
docker compose exec -u root spark-master python3 -m pip install pandas==2.0.3
```

```bash
docker compose exec -u root spark-worker python3 -m pip install pandas==2.0.3
```

Jalankan threshold tuning:

```bash
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://olist-spark-master:7077 /opt/spark-apps/06_threshold_tuning.py
```

Tahap ini melakukan evaluasi beberapa nilai threshold menggunakan data validasi, kemudian menguji threshold terpilih pada data testing.

### Step 7 — Prediction Analysis

Tahap ini menganalisis hasil prediksi model menggunakan empat kategori:

- True Positive (TP).
- True Negative (TN).
- False Positive (FP).
- False Negative (FN).

Analisis juga mencakup probabilitas keterlambatan dan kesalahan prediksi.

Jalankan:

```bash
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://olist-spark-master:7077 /opt/spark-apps/07_prediction_analysis.py
```

### Step 8 — Export Data Visualisasi

Tahap ini mengekspor data hasil analisis dari HDFS ke format CSV agar dapat digunakan untuk visualisasi menggunakan Matplotlib.

Jalankan:

```bash
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://olist-spark-master:7077 /opt/spark-apps/08_export_visualization_data.py
```

Buat direktori penyimpanan:

```cmd
mkdir outputs\analysis\visualization_data
```

Salin file CSV dari container Spark ke Windows:

```bash
docker cp olist-spark-master:/tmp/olist_visualization_data/. outputs/analysis/visualization_data/
```

Lima file CSV yang dihasilkan:

```text
visualization_data/
├── actual_distribution.csv
├── predicted_distribution.csv
├── confusion_matrix.csv
├── prediction_categories.csv
└── probability_analysis.csv
```

### Step 9 — Visualisasi Hasil Eksperimen

Tahap terakhir menghasilkan lima grafik menggunakan Matplotlib.

Instal Matplotlib jika belum tersedia:

```bash
python -m pip install matplotlib
```

Buat direktori visualisasi:

```cmd
mkdir outputs\analysis\visualizations
```

Jalankan script:

```cmd
python src\09_visualize_results.py
```

Grafik yang dihasilkan:

| File | Visualisasi |
|---|---|
| `01_actual_distribution.png` | Distribusi kelas aktual |
| `02_predicted_distribution.png` | Distribusi kelas hasil prediksi |
| `03_confusion_matrix.png` | Confusion Matrix |
| `04_prediction_categories.png` | Distribusi TP, TN, FP, dan FN |
| `05_probability_analysis.png` | Rata-rata probabilitas keterlambatan |

Seluruh grafik tersimpan di:

```text
outputs/analysis/visualizations/
```

## Hasil Eksperimen

Berdasarkan eksperimen yang telah dilakukan, dataset hasil preprocessing memiliki karakteristik sebagai berikut:

| Informasi | Jumlah |
|---|---:|
| Total pesanan valid | 96.470 |
| Pesanan tepat waktu | 88.644 |
| Pesanan terlambat | 7.826 |
| Persentase tepat waktu | 91,89% |
| Persentase terlambat | 8,11% |

Data menunjukkan adanya ketidakseimbangan kelas antara pesanan tepat waktu dan terlambat.

### Hasil EDA dan Analisis Korelasi

Berdasarkan `02b_eda.ipynb`, kualitas data tergolong baik: tidak ada duplikat kunci utama maupun orphan key antar tabel. Beberapa temuan penting:

- Missing value terdapat pada kolom timestamp pesanan (`order_delivered_customer_date` 2,98%, `order_delivered_carrier_date` 1,79%) dan `product_category_name` (1,85%).
- Terdapat 1.603 item dengan kategori produk kosong setelah join, serta 8 pesanan berstatus `delivered` tanpa tanggal penerimaan (dihapus saat pembentukan label).
- Validitas timestamp cukup baik; 1.359 pesanan memiliki tanggal serah ke kurir sebelum pembayaran disetujui (perlu dicatat sebagai anomali, bukan menghapus data).

Korelasi Pearson fitur terhadap target `is_late` relatif lemah, khas pada masalah klasifikasi dengan banyak faktor:

| Fitur | Korelasi |
|---|---:|
| `estimated_delivery_days` | -0,0598 |
| `same_state_ratio` | -0,0564 |
| `seller_count` | -0,0279 |
| `purchase_month` | -0,0254 |
| `total_freight` | +0,0253 |

Nilai korelasi yang rendah ini menjadi dasar pemilihan seluruh 12 fitur (tidak ada fitur yang dapat dieliminasi hanya berdasarkan korelasi linear), sekaligus menegaskan perlunya Class Weight dan threshold tuning. Untuk fitur kategorikal `customer_state`, Cramer's V terhadap `is_late` sebesar **0,1287** — asosiasi lemah namun non-trivial, dengan rentang late rate antar negara bagian cukup lebar (SP 5,89% vs AL 23,93%).

### Hasil Training (Step 4)

Hasil evaluasi model Logistic Regression dengan Class Weight pada data testing (80:20, seed=42):

| Metrik | Hasil |
|---|---:|
| Accuracy | `0,6575` |
| Weighted Precision | `0,8856` |
| Weighted Recall | `0,6575` |
| Weighted F1-score | `0,7335` |
| AUC | `0,7022` |
| Late Precision | `0,1494` |
| Late Recall | `0,6519` |
| Late F1-score | `0,2431` |

### Hasil Perbandingan Class Weight (Step 5)

Perbandingan model tanpa Class Weight (baseline) dan dengan Class Weight pada data testing yang sama:

| Metrik | Baseline | Weighted |
|---|---:|---:|
| Accuracy | `0,9156` | `0,6575` |
| Weighted F1 | `0,8753` | `0,7335` |
| AUC | `0,7012` | `0,7022` |
| Late Precision | `0,0000` | `0,1494` |
| Late Recall | `0,0000` | `0,6519` |
| Late F1 | `0,0000` | `0,2431` |

**Interpretasi:** 
Pembobotan kelas menaikkan recall kelas Late dari `0,0000` menjadi `0,6519` dengan kenaikan precision `0,0000` → `0,1494`, sehingga F1 kelas Late membaik dari `0,0000` ke `0,2431`."

> **Catatan:** Hasil Step 4 dan Step 5 berasal dari pembagian data 80:20 (`seed=42`) dan merupakan eksperimen terpisah — model final yang digunakan pada Step 7–9 dibangun ulang di Step 6.

### Hasil Evaluasi Threshold Tuning

Model menggunakan 12 fitur dan threshold terpilih sebesar 0,60 berdasarkan F1-score kelas terlambat pada data validasi.

Hasil pengujian pada data testing:

| Metrik | Hasil |
|---|---:|
| Accuracy | 0,8024 |
| Precision (Late) | 0,1873 |
| Recall (Late) | 0,4250 |
| F1-score (Late) | 0,2600 |

Confusion Matrix:

| Aktual / Prediksi | On-time | Late |
|---|---:|---:|
| On-time | 14.792 | 2.903 |
| Late | 905 | 669 |

**Catatan:** Nilai evaluasi tersebut merupakan hasil eksperimen threshold tuning dengan pembagian data training, validation, dan testing sebesar 64:16:20. Hasilnya tidak boleh dibandingkan secara langsung dengan eksperimen yang menggunakan pembagian data berbeda tanpa mempertimbangkan perbedaan data testing.

## Penyimpanan Hasil

Hasil pemrosesan dan eksperimen disimpan dalam Hadoop HDFS:

```text
/olist/
├── raw/
├── processed/
│   └── model_dataset/
└── results/
    ├── logistic_regression_12_features_model/
    ├── logistic_regression_12_features_predictions/
    ├── logistic_regression_12_features_threshold_model/
    ├── logistic_regression_12_features_threshold_predictions/
    └── prediction_analysis/
```

## Catatan Penting

1. Jalankan setiap tahap secara berurutan agar data yang dibutuhkan tersedia.
2. Pastikan seluruh container Docker berjalan sebelum menjalankan Spark Submit.
3. Dataset mentah tersedia di `data/raw/`.
4. Direktori hasil eksperimen di HDFS dibuat selama pipeline berjalan.
5. Instalasi NumPy dan Pandas di dalam container perlu dilakukan kembali jika container dibuat ulang dan package tidak dipertahankan.
6. Pastikan file hasil preprocessing dan model tersedia sebelum menjalankan tahap lanjutan.
7. Perintah dan konfigurasi dalam panduan ini disusun berdasarkan lingkungan Docker Compose proyek.

## Lisensi dan Sumber Dataset

Dataset berasal dari Brazilian E-Commerce Public Dataset by Olist.

Sumber dataset: [Kaggle — Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
