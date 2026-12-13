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
olist-bigdata/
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
cd olist-bigdata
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

Seluruh proses eksperimen dijalankan secara bertahap menggunakan Apache Spark dan Hadoop HDFS.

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
