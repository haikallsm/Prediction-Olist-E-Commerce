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
6. Menganalisis dataset model menggunakan **minimal 3 query Spark SQL** (analisis wilayah, kompleksitas pesanan, dan tren bulanan vs pengiriman lokal/antar negara bagian).
7. Mengukur **skalabilitas dan waktu eksekusi** (read, transform, train) pada data latih yang digandakan `1x`, `5x`, dan `10x`.
8. Menyimpan hasil prediksi dan ringkasan evaluasi ke **MongoDB (NoSQL)** sebagai pelengkap HDFS pada arsitektur Big Data.
9. Menyajikan hasil eksperimen melalui visualisasi.

## Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman |
| Apache Spark 3.5.6 | Distributed Data Processing |
| Spark MLlib | Machine Learning |
| Hadoop HDFS 3.4.3 | Distributed Storage |
| Docker & Docker Compose | Containerization |
| MongoDB 7 | Penyimpanan NoSQL hasil prediksi & ringkasan evaluasi |
| mongoimport / mongosh | Impor & verifikasi data ke MongoDB |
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
│   │   ├── eda/
│   │   ├── spark_sql/
│   │   ├── metrics/
│   │   ├── visualization_data/
│   │   └── visualizations/
│   └── predictions/
│       ├── predictions.json
│       └── evaluation_summary.json
│
├── scripts/
│
├── src/
│   ├── 01_data_exploration.py
│   ├── 02_data_understanding.py
│   ├── 02b_eda.ipynb
│   ├── 03_prepare_dataset.py
│   ├── 03b_spark_sql_analysis.py
│   ├── 04_train_logistic_regression.py
│   ├── 05_compare_class_weight.py
│   ├── 06_threshold_tuning.py
│   ├── 06b_scalability_benchmark.py
│   ├── 07_prediction_analysis.py
│   ├── 08_export_visualization_data.py
│   └── 09_visualize_results.py
│
├── docker-compose.yml
├── requirements.txt
├── run.txt
├── .gitignore
└── README.md
```

> **Catatan mount volume:** folder `outputs/` di-mount ke container `spark-master` sebagai `/opt/spark-outputs` dan ke `olist-mongodb` sebagai `/data/outputs` (read-only). Karena itu seluruh artefak baru (CSV Spark SQL, `scalability_benchmark.csv`, `predictions.json`, `evaluation_summary.json`) **langsung muncul di folder proyek tanpa `docker cp`**.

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
| spark-master | Spark Master | 8080 / 7077 |
| spark-worker | Spark Worker | 8081 |
| olist-mongodb | MongoDB 7 (NoSQL) | 27017 |

Dashboard dapat diakses melalui browser:

- Hadoop NameNode: http://localhost:9870
- Hadoop DataNode: http://localhost:9864
- Spark Master: http://localhost:8080
- Spark Worker: http://localhost:8081
- MongoDB: port 27017 (diakses lewat `mongosh` di dalam container)

Verifikasi seluruh service:

```bash
docker compose ps
```

## Alur Eksperimen

Eksperimen dijalankan bertahap dalam **dua lingkungan** yang berbeda:

| Lingkungan | Tahap | Alasan |
|---|---|---|
| **Apache Spark + HDFS (Docker)** | Step 1, 2, 3–3b, 4–8 | Pemrosesan data terdistribusi — inti mata kuliah Big Data |
| **MongoDB (Docker)** | Step 10–11 | Penyimpanan NoSQL hasil prediksi & ringkasan evaluasi |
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

### Step 3b — Analisis Bisnis dengan Spark SQL

Tahap ini mewajibkan analisis terstruktur menggunakan **Spark SQL (`spark.sql()`)** pada dataset bersih hasil join.

Skrip `03b_spark_sql_analysis.py`:

1. Membaca `model_dataset` dari HDFS dan mendaftarkannya sebagai **temporary view `model_dataset`**.
2. Menjalankan **tiga query terpisah** dengan output tabel terminal yang jelas:

| Query | Analisis | Metrik |
|---|---|---|
| 1 | **Wilayah** — Top 10 `customer_state` | `total_orders`, `avg_freight`, `late_rate` |
| 2 | **Kompleksitas Pesanan** — `seller_count = 1` vs `> 1` | `late_rate`, `avg_estimated_delivery_days` |
| 3 | **Tren Bulanan & Lokal vs Antar-Negara Bagian** — per `purchase_month` | `late_rate_same_state` (`same_state_ratio = 1`) vs `late_rate_cross_state` (`< 1`) |

Jalankan:

```bash
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://olist-spark-master:7077 /opt/spark-apps/03b_spark_sql_analysis.py
```

Karena folder `outputs/` di-mount ke container Spark, hasil langsung tersedia di folder proyek:

```cmd
dir outputs\analysis\spark_sql
```

```text
outputs/analysis/spark_sql/
├── query1_top_states.csv
├── query2_single_vs_multi_seller.csv
└── query3_monthly_local_vs_interstate.csv
```

### Step 4 — Training Logistic Regression

> **SPLIT KONSTAN (berlaku untuk Step 4, 5, 6, dan 6b):**
> `64% Train : 16% Validation : 20% Test` dengan `seed = 42`.
> Seluruh skenario (Baseline, Weighted, Weighted + Threshold Optimal) dievaluasi pada **data uji 20% yang sama persis**, sehingga seluruh tabel metrik dapat dibandingkan langsung (*apple-to-apple*).
> Sebagai bukti, setiap skrip mencetak baris `TEST FINGERPRINT | rows=... | checksum=...` yang **harus identik** antar skrip. Step 7 tidak memecah data — ia membaca prediksi test set hasil Step 6, sehingga `PREDICTION FINGERPRINT`-nya juga ikut identik.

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

Skrip ini juga mencetak **benchmark waktu eksekusi** dan **fingerprint data uji** sebagai bukti konsistensi:

```text
TEST FINGERPRINT | rows=19.xxx | checksum=xxxxxxxxx
Read HDFS (seconds): x.xxx
Model fit (seconds): x.xxx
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

Output tambahan (langsung tersedia di folder proyek tanpa `docker cp`):

```text
outputs/analysis/metrics/metrics_comparison.json
```

File tersebut memuat metrik skenario **Baseline (threshold 0,50)** dan **Weighted (threshold 0,50)**, confusion matrix, konfigurasi split, fingerprint data uji, serta waktu baca/latih — dan akan digabungkan pada Step 8.

```cmd
type outputs\analysis\metrics\metrics_comparison.json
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

Output tambahan:

```text
outputs/analysis/metrics/metrics_threshold_tuning.json
```

```cmd
type outputs\analysis\metrics\metrics_threshold_tuning.json
```

Skrip ini juga menyimpan kolom `customer_state`, `estimated_delivery_days`, dan `late_probability` pada file prediksi, sehingga siap diekspor ke JSON pada Step 7.

### Step 6b — Benchmark Skalabilitas dan Waktu Eksekusi

Tahap ini mengukur **skalabilitas** dan **waktu komputasi Spark** menggunakan `time.time()` pada tiga tahap:

| Tahap | Yang diukur |
|---|---|
| Stage 1 | Pembacaan dataset dari HDFS (`read`) |
| Stage 2 | Waktu latih `model.fit()` untuk data latih **1x, 5x, dan 10x** (penggandaan menggunakan `.union()`) |
| Stage 3 | Waktu transform/inferensi pada data uji |

Data latih di-`persist()` terlebih dahulu agar perbandingan 1x/5x/10x mencerminkan skala komputasi, bukan pembacaan ulang disk. Eksperimen dijalankan pada mode klaster `spark://olist-spark-master:7077`.

Jalankan:

```bash
docker compose exec spark-master /opt/spark/bin/spark-submit --master spark://olist-spark-master:7077 /opt/spark-apps/06b_scalability_benchmark.py
```

Tabel perbandingan tersimpan di:

```cmd
type outputs\analysis\scalability_benchmark.csv
```

```text
scale_multiplier,train_rows,read_seconds,transform_seconds,train_seconds
1,61.xxx,x.xxx,x.xxx,x.xxx
5,309.xxx,x.xxx,x.xxx,x.xxx
10,617.xxx,x.xxx,x.xxx,x.xxx
```

### Step 7 — Prediction Analysis + Ekspor JSON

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

Tahap ini juga mengekspor hasil prediksi data uji ke **format JSON**:

| Lokasi | Format | Perintah verifikasi |
|---|---|---|
| HDFS `/olist/results/predictions_json` | JSON-Lines (native Spark) | `docker compose exec namenode hdfs dfs -ls /olist/results/predictions_json` |
| Lokal `outputs/predictions/predictions.json` | JSON array (siap `mongoimport --jsonArray`) | `dir outputs\predictions` |

Kolom yang diekspor: `order_id`, `customer_state`, `estimated_delivery_days`, `is_late`, `prediction`, `late_probability`.

### Step 8 — Export Data Visualisasi + Evaluation Summary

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

Selain lima file CSV, tahap ini menyusun **`outputs/predictions/evaluation_summary.json`** yang memuat:

- Konfigurasi split dan fingerprint data uji (bukti seluruh skenario memakai test set yang sama).
- Metrik lengkap seluruh skenario: **Baseline (0,50)**, **Weighted (0,50)**, dan **Weighted + Threshold Optimal**.
- Hasil uji skalabilitas **1x, 5x, 10x** beserta waktu baca/transform/latih.

```cmd
type outputs\predictions\evaluation_summary.json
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

### Step 10 — Impor Hasil ke MongoDB (NoSQL)

Tahap ini menyimpan hasil prediksi dan ringkasan evaluasi ke **MongoDB 7** sebagai komponen arsitektur Big Data (HDFS untuk data terdistribusi + NoSQL untuk penyimpanan hasil analisis).

**1. Pastikan service berjalan dan tools tersedia**

```bash
docker compose ps
```

```bash
docker compose exec olist-mongodb mongoimport --version
```

```bash
docker compose exec olist-mongodb mongosh --version
```

**2. Impor prediksi data uji (±19 ribu dokumen) ke collection `predictions`**

```bash
docker compose exec olist-mongodb mongoimport --host 127.0.0.1 --port 27017 --db olist_results --collection predictions --jsonArray --drop --file /data/outputs/predictions/predictions.json
```

> File `predictions.json` berupa **JSON array** sehingga wajib memakai flag `--jsonArray`. Path `/data/outputs/...` berasal dari mount `./outputs:/data/outputs:ro` pada service `olist-mongodb`.

**3. Impor ringkasan evaluasi (1 dokumen) ke collection `evaluation_summary`**

```bash
docker compose exec olist-mongodb mongoimport --host 127.0.0.1 --port 27017 --db olist_results --collection evaluation_summary --drop --file /data/outputs/predictions/evaluation_summary.json
```

### Step 11 — Verifikasi Pembacaan MongoDB

**1. Ringkasan: daftar collection, jumlah dokumen, dan contoh dokumen**

Perintah berikut tidak mengandung karakter `$`, sehingga aman dijalankan di PowerShell, cmd, maupun bash:

```bash
docker compose exec olist-mongodb mongosh --quiet --eval "const d = db.getSiblingDB('olist_results'); print('collections : ' + d.getCollectionNames().join(', ')); print('predictions : ' + d.predictions.countDocuments() + ' dokumen'); print('late (1)    : ' + d.predictions.countDocuments({is_late: 1})); print('on-time (0) : ' + d.predictions.countDocuments({is_late: 0})); printjson(d.predictions.findOne()); printjson(d.evaluation_summary.findOne());"
```

**2. Baca 3 prediksi pesanan terlambat**

```bash
docker compose exec olist-mongodb mongosh --quiet --eval "const d = db.getSiblingDB('olist_results'); printjson(d.predictions.find({is_late: 1}).limit(3).toArray());"
```

**3. Agregasi: rata-rata probabilitas keterlambatan per kelas prediksi**

Karena perintah ini mengandung operator aggregation (`$group`, `$avg`), gunakan **kutip tunggal** agar karakter `$` tidak diekspansi oleh shell:

```powershell
docker compose exec olist-mongodb mongosh --quiet --eval "const d = db.getSiblingDB("olist_results"); printjson(d.predictions.aggregate([{$group:{_id:"$prediction",jumlah:{$sum:1},rata_rata_probabilitas:{$avg:"$late_probability"}}},{$sort:{_id:1}}]).toArray());"
```

> Bentuk kutip tunggal di atas juga aman untuk bash.

**4. Cetak metrik seluruh skenario dan hasil skalabilitas dari `evaluation_summary`**

```bash
docker compose exec olist-mongodb mongosh --quiet --eval "const d = db.getSiblingDB('olist_results'); const s = d.evaluation_summary.findOne(); print('scenario : accuracy / late_f1'); Object.keys(s.scenarios).forEach(k => print('  ' + k + ' : ' + s.scenarios[k].accuracy + ' / ' + s.scenarios[k].late_f1)); print('scalability : ' + s.scalability.map(r => r.scale_multiplier + 'x=' + r.train_seconds + 's').join(', '));"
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

Seluruh eksperimen (Step 4, 5, 6, 6b, dan 7) dijalankan pada split konstan **`64:16:20` (`seed=42`)** dengan bukti keterulangan:

- **`TEST FINGERPRINT`:** `rows=19,193 | checksum=-2438312247` (`test_fingerprint_match: true`)
- **Distribusi split:** Train `62.003` baris (`57.001` tepat waktu, `5.002` terlambat), Validation `15.274` baris, Test `19.193` baris (`17.573` tepat waktu, `1.620` terlambat)
- **Waktu eksekusi Step 4:** `Read HDFS = 7,118s`, `Model fit = 10,907s`

Hasil evaluasi model Logistic Regression dengan Class Weight (`11,3956`) pada data testing:

| Metrik | Hasil |
|---|---:|
| Accuracy | `0,6573` |
| Weighted Precision | `0,8852` |
| Weighted Recall | `0,6573` |
| Weighted F1-score | `0,7333` |
| AUC | `0,7020` |
| Late Precision | `0,1489` |
| Late Recall | `0,6488` |
| Late F1-score | `0,2422` |

Confusion Matrix (Step 4): `TP = 1.051`, `FP = 6.009`, `FN = 569`, `TN = 11.564`.

### Hasil Perbandingan Class Weight (Step 5)

Perbandingan model tanpa Class Weight (Baseline) dan dengan Class Weight (`11,3956`) pada data uji yang sama (`64:16:20`, `seed=42`, `checksum=-2438312247`):

| Metrik | Baseline (0,50) | Weighted (0,50) |
|---|---:|---:|
| Accuracy | `0,9156` | `0,6573` |
| Weighted F1 | `0,8753` | `0,7333` |
| AUC | `0,7008` | `0,7020` |
| Late Precision | `0,0000` | `0,1489` |
| Late Recall | `0,0000` | `0,6488` |
| Late F1 | `0,0000` | `0,2422` |
| Confusion Matrix | `TP=0, FP=0, FN=1620, TN=17573` | `TP=1051, FP=6009, FN=569, TN=11564` |
| Waktu Latih (`fit`) | `11,565s` | `4,137s` |

**Interpretasi:** 
Meskipun model Baseline memiliki `Accuracy` tinggi (`0,9156`), model gagal mendeteksi seluruh 1.620 pesanan terlambat (`Late Recall = 0,0000`). Pembobotan kelas (`11,3956`) berhasil menaikkan `Late Recall` menjadi `0,6488` dan `Late F1` menjadi `0,2422`, dengan *trade-off* berupa penurunan `Accuracy` (`0,6573`) dan kenaikan *false positive* (`6.009`).

### Hasil Evaluasi Threshold Tuning

Pemindaian *threshold* dari `0,10` hingga `0,90` pada data validasi (`15.274` baris) menghasilkan ambang terbaik **`0,60`** (Validation Precision `0,1784`, Recall `0,4012`, F1 `0,2469`).

Hasil pengujian pada data testing (`19.193` baris, `seed=42`, `checksum=-2438312247`):

| Metrik | Hasil (Threshold `0,60`) |
|---|---:|
| Accuracy | `0,8031` |
| Precision (Late) | `0,1889` |
| Recall (Late) | `0,4049` |
| F1-score (Late) | `0,2577` |
| Waktu Latih (`fit`) | `10,731s` |

Confusion Matrix (`threshold = 0,60`):

| Aktual / Prediksi | On-time | Late |
|---|---:|---:|
| On-time | 14.757 | 2.816 |
| Late | 964 | 656 |

**Ringkasan Perbandingan 3 Skenario (Apple-to-Apple, `seed=42`):**

| Skenario | Threshold | Accuracy | Late Precision | Late Recall | Late F1 |
|---|---:|---:|---:|---:|---:|
| Baseline (tanpa weight) | `0,50` | `0,9156` | `0,0000` | `0,0000` | `0,0000` |
| Weighted (`11,3956`) | `0,50` | `0,6573` | `0,1489` | `0,6488` | `0,2422` |
| **Weighted + Optimal Threshold** | **`0,60`** | **`0,8031`** | **`0,1889`** | **`0,4049`** | **`0,2577`** |

### Hasil Analisis Spark SQL (Step 3b) — untuk diisi setelah run ulang

Output tiga query `spark.sql()` dari `03b_spark_sql_analysis.py` (sumber: `outputs/analysis/spark_sql/`):

**Query 1 — Top 10 wilayah (`query1_top_states.csv`)**

| customer_state | total_orders | avg_freight | late_rate (%) |
|---|---:|---:|---:|
| SP | 40.494 | 17,33 | 5,89 |
| RJ | 12.350 | 23,95 | 13,47 |
| MG | 11.354 | 23,46 | 5,61 |
| RS | 5.344 | 24,81 | 7,15 |
| PR | 4.923 | 23,49 | 5,00 |
| SC | 3.546 | 24,85 | 9,76 |
| BA | 3.256 | 29,96 | 14,04 |
| DF | 2.080 | 23,86 | 7,07 |
| ES | 1.995 | 24,57 | 12,23 |
| GO | 1.957 | 26,25 | 8,18 |

**Query 2 — Single vs multi seller (`query2_single_vs_multi_seller.csv`)**

| order_complexity | total_orders | late_rate (%) | avg_estimated_delivery_days |
|---|---:|---:|---:|
| multi_seller | 1.275 | 1,41 | 26,06 |
| single_seller | 95.195 | 8,20 | 24,35 |

**Query 3 — Tren bulanan: same state vs cross state (`query3_monthly_local_vs_interstate.csv`)**

| purchase_month | total_orders | late_rate_same_state (%) | late_rate_cross_state (%) |
|---:|---:|---:|---:|
| 1 | 7.819 | 3,45 | 7,74 |
| 2 | 8.208 | 7,32 | 16,32 |
| 3 | 9.549 | 8,97 | 21,56 |
| 4 | 9.101 | 3,14 | 7,59 |
| 5 | 10.294 | 5,61 | 7,26 |
| 6 | 9.231 | 2,11 | 2,27 |
| 7 | 10.028 | 4,64 | 3,76 |
| 8 | 10.544 | 12,86 | 3,98 |
| 9 | 4.151 | 3,86 | 5,87 |
| 10 | 4.743 | 4,76 | 5,20 |
| 11 | 7.288 | 8,67 | 17,14 |
| 12 | 5.514 | 3,36 | 11,23 |

### Hasil Benchmark Skalabilitas (Step 6b)

Sumber angka: `outputs/analysis/scalability_benchmark.csv` dan `outputs/predictions/evaluation_summary.json`.

| scale_multiplier | train_rows | read_seconds | transform_seconds | train_seconds |
|---:|---:|---:|---:|---:|
| 1x | 62.003 | 7,239 | 0,228 | 10,603 |
| 5x | 310.015 | 7,239 | 0,228 | 7,204 |
| 10x | 620.030 | 7,239 | 0,228 | 9,713 |

**Interpretasi:** Waktu latih pada skala `5x` (`7,204s`) dan `10x` (`9,713s`) tercatat lebih singkat dibandingkan `1x` (`10,603s`). Hal ini disebabkan oleh efek *JVM warm-up* dan *caching* / inisialisasi awal *executor* Spark pada iterasi pertama di lingkungan klaster lokal terkontainerisasi.

### Hasil Integrasi & Agregasi MongoDB (Step 10–11)

Impor data menggunakan `mongoimport` (`100.20.1`) ke database `olist_results`:

- Koleksi `predictions`: **`19.193` dokumen** berhasil diimpor (`0 failed`) — terdiri dari `1.620` aktual terlambat (`is_late: 1`) dan `17.573` tepat waktu (`is_late: 0`).
- Koleksi `evaluation_summary`: **`1` dokumen** berisi konfigurasi split, `test_fingerprint`, metrik ketiga skenario, dan hasil skalabilitas.

Hasil query agregasi (`$group`, `$sum`, `$avg`) melalui `mongosh`:

| Prediksi (`_id`) | Jumlah Dokumen | Rata-rata `late_probability` |
|---:|---:|---:|
| 0 (On-time) | 15.721 | `0,4017` |
| 1 (Late) | 3.472 | `0,6868` |

## Penyimpanan Hasil

### 1. Hadoop HDFS (storage terdistribusi)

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
    ├── prediction_analysis/
    ├── lr_baseline_model/
    ├── lr_weighted_model/
    ├── lr_baseline_predictions/
    ├── lr_weighted_predictions/
    └── predictions_json/            (JSON prediksi data uji, Step 7)
```

### 2. Folder lokal `outputs/` (di-mount ke container)

```text
outputs/
├── analysis/
│   ├── spark_sql/                   (Step 3b)
│   │   ├── query1_top_states.csv
│   │   ├── query2_single_vs_multi_seller.csv
│   │   └── query3_monthly_local_vs_interstate.csv
│   ├── metrics/                     (Step 5 & 6)
│   │   ├── metrics_comparison.json
│   │   └── metrics_threshold_tuning.json
│   ├── scalability_benchmark.csv    (Step 6b)
│   ├── visualization_data/          (Step 8)
│   └── visualizations/              (Step 9)
└── predictions/                     (Step 7 & 8)
    ├── predictions.json
    └── evaluation_summary.json
```

### 3. MongoDB (NoSQL)

```text
mongodb://localhost:27017/
└── olist_results/
    ├── predictions/            ~19.000 dokumen (data uji)
    │     order_id, customer_state, estimated_delivery_days,
    │     is_late, prediction, late_probability
    └── evaluation_summary/     1 dokumen
          split, test_fingerprint, scenarios (3),
          scalability (1x/5x/10x), stage_timing_seconds
```

## Catatan Penting

1. Jalankan setiap tahap secara berurutan agar data yang dibutuhkan tersedia.
2. Pastikan seluruh container Docker berjalan sebelum menjalankan Spark Submit.
3. Dataset mentah tersedia di `data/raw/`.
4. Direktori hasil eksperimen di HDFS dibuat seluruh pipeline berjalan.
5. Instalasi NumPy dan Pandas di dalam container perlu dilakukan kembali jika container dibuat ulang dan package tidak dipertahankan.
6. Pastikan file hasil preprocessing dan model tersedia sebelum menjalankan tahap lanjutan.
7. Perintah dan konfigurasi dalam panduan ini disusun berdasarkan lingkungan Docker Compose proyek.
8. Folder `outputs/` di-mount ke `spark-master` (`/opt/spark-outputs`) dan `olist-mongodb` (`/data/outputs`, read-only). Jika muncul `permission denied` saat menulis, jalankan `docker compose exec -u root spark-master chmod 777 /opt/spark-outputs` atau jalankan `spark-submit` dengan `docker compose exec -u root ...`.
9. `mongoimport --jsonArray` hanya untuk `predictions.json` (JSON array); `evaluation_summary.json` adalah satu dokumen dan diimpor tanpa flag tersebut.
10. Perintah `mongosh --eval` yang mengandung operator aggregation (`$group`, `$avg`, `$sort`) harus ditulis dengan **kutip tunggal** agar karakter `$` tidak diekspansi shell.
11. Seluruh file JSON/CSV di `outputs/` di-ignore `.gitignore` — gunakan `git add -f` bila artefak tersebut perlu ikut ter-commit sebagai bukti eksperimen.

## Lisensi dan Sumber Dataset

Dataset berasal dari Brazilian E-Commerce Public Dataset by Olist.

Sumber dataset: [Kaggle — Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce)
