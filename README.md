# Delivery Delay Prediction

Model klasifikasi untuk memprediksi risiko keterlambatan pengiriman logistik, menggunakan hanya informasi yang sudah tersedia **sebelum** paket dikirim.

**🔗 Coba aplikasinya langsung: [delivery-delayed-prediction.streamlit.app](https://delivery-delayed-prediction.streamlit.app/)**

Take Home Test — Data Science & Machine Learning
Aditiya Fazri Hidayat · Dibimbing.id Batch 41

---

## Problem

Perusahaan logistik umumnya baru tahu sebuah pengiriman terlambat setelah kejadian, sehingga tim operasional selalu bereaksi, bukan mengantisipasi. Project ini membangun model yang bisa menandai risiko keterlambatan sejak order dibuat, supaya tim ops bisa memprioritaskan pengiriman berisiko dan memberi ekspektasi waktu yang lebih realistis ke pelanggan.

## Dataset

Delivery Logistics Dataset, 25.000 baris, 15 kolom, disediakan sebagai bagian dari take home test.

- Missing value: 0 · Baris duplikat: 0
- Distribusi target: 73,3% on-time / 26,7% delayed

**4 kolom dibuang karena data leakage** (nilainya baru ada setelah pengiriman selesai): `delivery_status`, `delivery_rating`, `delivery_time_hours`, `expected_time_hours`.

**2 kolom lain dibuang**: `delivery_cost` (korelasi 0,99 dengan `distance_km`), `delivery_id` (498 duplikat, bukan identifier unik).

**9 fitur yang dipakai**: `delivery_partner`, `package_type`, `vehicle_type`, `delivery_mode`, `region`, `weather_condition`, `distance_km`, `package_weight_kg`, dan `distance_category` (fitur hasil feature engineering — pengelompokan jarak jadi DEKAT/SEDANG/JAUH).

## Temuan Kunci

`delivery_mode` adalah fitur paling dominan (68,5% feature importance), tapi investigasi lebih lanjut menunjukkan express bukan lebih lambat secara operasional, waktu antar aktual hampir sama di semua layanan (~6,2 jam), yang beda cuma waktu yang dijanjikan (express 4,5 jam, jauh di bawah realitanya). Detail lengkap investigasi ini ada di notebook dan slide presentasi.

## Hasil Model

| Model | ROC-AUC (test) | Akurasi | Recall (Delayed) |
|---|---|---|---|
| Logistic Regression (baseline) | 0.9616 | 0.8976 | 0.80 |
| **Random Forest (tuned)** | **0.9665** | 0.8968 | **0.81** |

Tuning: `GridSearchCV` + 5-fold `StratifiedKFold`, param terbaik `max_depth=12`, `n_estimators=300`.

Confusion Matrix (Random Forest, 5.000 data test): TN 3398 · FP 268 · FN 248 · TP 1086 — dari 1.334 pengiriman yang benar-benar terlambat, 1.086 (81%) berhasil ditandai lebih awal.

Feature importance kalau dikelompokkan: **jenis layanan (68,5%) + cuaca (11,3%) + jarak (10,1%) = 90%** dari total sinyal. Sisanya (partner, kendaraan, region, jenis paket) masing-masing di bawah 2,5%.

## Struktur Project

```
├── data/                     <- Delivery_Logistics.csv
├── notebooks/                <- full pipeline: EDA sampai modeling
├── src/
│   ├── config.py             <- path config
│   ├── dataset.py            <- load data mentah
│   ├── features.py           <- feature engineering & preprocessing
│   └── modeling/train.py     <- training, tuning, evaluasi
├── app/app.py                <- aplikasi Streamlit
├── models/                   <- model hasil training (.pkl)
├── Dockerfile
└── requirements.txt
```

## Cara Menjalankan

```bash
# setup
python -m venv venv
venv\Scripts\Activate.ps1        # Windows
pip install -r requirements.txt

# training ulang
python src/modeling/train.py

# jalankan aplikasi
streamlit run app/app.py
```

Atau lewat Docker:

```bash
docker build -t delivery-delay .
docker run -p 8501:8501 delivery-delay
```

## Deployment

Live demo: **[delivery-delayed-prediction.streamlit.app](https://delivery-delayed-prediction.streamlit.app/)**

Aplikasi Streamlit menerima 8 parameter pengiriman dan mengeluarkan prediksi delayed/on-time beserta probability-nya. Fitur `distance_category` dihitung otomatis lewat fungsi yang sama persis dengan yang dipakai saat training, jadi definisinya konsisten. Environment dibungkus Docker supaya reproducible di mesin mana pun.

## Limitasi

Model sangat bergantung pada `delivery_mode` (68,5% importance) — kalau perusahaan mengubah SLA, model wajib dilatih ulang. Dua pola terkuat di dataset (janji waktu vs realita, efek cuaca yang seragam di semua kendaraan) mengindikasikan dataset ini kemungkinan sintetis, jadi angka performa belum tentu bertahan persis di data lapangan asli, meski metodologinya tetap valid.

## Tech Stack

Python 3.12 · pandas · scikit-learn · Streamlit · joblib · matplotlib · seaborn · Docker