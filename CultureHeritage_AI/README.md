# CultureHeritage AI
**Cultural Artwork Classification Using Machine Learning**

| Identitas | Keterangan |
|---|---|
| Nama | Ghazi Alghifari Azizi |
| NIM | 202510370110053 |
| Program studi | Informatika — Universitas Muhammadiyah Malang |
| Mata kuliah | Pembelajaran Mesin (UAP) |
| Tema | Culture |
| Jenis data | Tabular |

## Tentang Proyek

CultureHeritage AI merupakan aplikasi berbasis web yang menggunakan machine learning untuk mengklasifikasikan karya seni dari koleksi Museum of Modern Art (MoMA). Proyek ini dibuat untuk membantu pengguna mengenali kategori karya seni berdasarkan informasi katalog, seperti bahan pembuatan, kebangsaan seniman, tahun pembuatan, dan ukuran karya.

Aplikasi tidak membutuhkan foto. Pengguna cukup mengisi karakteristik karya pada formulir, kemudian model memberikan prediksi kategori beserta skor prediksinya. Proyek ini mendukung eksplorasi warisan budaya melalui data dan memperlihatkan perbandingan performa dua model pembelajaran mesin.

## Dataset

Dataset yang digunakan adalah **[Museum of Modern Art Collection — Kaggle](https://www.kaggle.com/datasets/mfrancis23/museum-of-modern-art-collection)**, snapshot 19 Agustus 2020 dari katalog MoMA. Data sumber merupakan metadata koleksi, bukan dataset gambar.

| Informasi | Jumlah |
|---|---:|
| Data awal | 138.161 baris |
| Kolom awal | 29 |
| Data setelah preprocessing | 91.190 baris |
| Fitur model | 12 |
| Kelas target | 8 |

Target prediksi adalah kolom `Classification`. Delapan kategori karya seni asli yang dipilih:

- Architecture — Arsitektur
- Design — Desain
- Drawing — Gambar
- Illustrated Book — Buku ilustrasi
- Painting — Lukisan
- Photograph — Fotografi
- Print — Seni cetak
- Sculpture — Patung

![Distribusi kategori data bersih](artifacts/class_distribution.png)

Metadata koleksi pada repositori sumber MoMA tersedia dengan lisensi CC0. [Sumber asli dataset](https://github.com/MuseumofModernArt/collection). File CSV berasal dari Kaggle dan disimpan di `data/raw/Artworks.csv` pada paket lokal.

## Cara Kerja Sistem

```mermaid
flowchart TD
    A[Dataset Kaggle] --> B[Exploratory Data Analysis]
    B --> C[Preprocessing]
    C --> D[Split Train 80% / Validation 10% / Test 10%]
    D --> E[Random Forest]
    D --> F[XGBoost]
    E --> G[Evaluasi dan Perbandingan]
    F --> G
    G --> H[Penyimpanan Model]
    H --> I[Aplikasi Streamlit]
    I --> J[Prediksi Kategori Karya Seni]
```

### 1. Eksplorasi data

Dataset diperiksa untuk mengetahui jumlah baris, kolom, data kosong, distribusi kelas, dan karakteristik karya seni.

### 2. Preprocessing

- Memilih delapan kelas yang menjadi cakupan proyek.
- Membersihkan data tanpa bahan atau ukuran yang berguna, duplikat fitur-label, dan input identik dengan label berbeda.
- Menyeragamkan teks medium dan kebangsaan seniman.
- Mengambil tahun pertama yang tercatat dan mengubah ukuran menjadi nilai numerik.
- Mengubah medium menjadi fitur numerik dengan TF-IDF serta nationality dengan one-hot encoding. Nilai numerik kosong diisi dengan median data train dan indikator missing.
- Mengecualikan fitur yang tidak relevan atau dapat memberikan jalan pintas, seperti ID, judul, nama seniman, Department, URL, data akuisisi serta target Classification itu sendiri.

| Pembagian data | Jumlah | Tujuan |
|---|---:|---|
| Training (80%) | 72.952 | Melatih model |
| Validation (10%) | 9.119 | Memilih hyperparameter |
| Testing (10%) | 9.119 | Menguji performa akhir |

Transformasi data hanya dipelajari dari training set. Pembagian dilakukan secara stratified agar proporsi kategori tetap terjaga.

### 3. Training model

**Random Forest** menggunakan banyak pohon keputusan dan menggabungkan hasilnya. Konfigurasi terpilih menggunakan 110 pohon, kedalaman maksimum 22, dan minimal dua sampel pada daun.

**XGBoost** membangun pohon keputusan secara bertahap untuk memperbaiki kesalahan sebelumnya. Konfigurasi terpilih menggunakan 160 pohon, kedalaman maksimum 6, dan learning rate 0,10.

Masing-masing model diuji dengan dua konfigurasi hyperparameter. Pemilihan model didasarkan pada nilai F1-score macro pada validation set sebelum evaluasi test.

### 4. Hasil evaluasi dan analisis

Hasil berikut berasal dari training aktual menggunakan dataset MoMA:

| Metrik | Random Forest | XGBoost |
|---|---:|---:|
| Accuracy | 87,83% | **93,60%** |
| Precision macro | 82,20% | **91,95%** |
| Recall macro | 85,96% | **87,90%** |
| F1-score macro | 82,97% | **89,61%** |
| ROC-AUC macro OVR | 98,59% | **99,37%** |

![Perbandingan hasil kedua model](artifacts/model_comparison.png)

XGBoost terpilih karena F1 macro validation sebesar 88,97%, lebih tinggi daripada Random Forest sebesar 81,37%. Pada test set, XGBoost unggul 5,77 poin persentase accuracy dan 6,64 poin persentase F1 macro. Macro F1 digunakan karena jumlah data setiap kategori tidak seimbang.

![Confusion matrix XGBoost](artifacts/confusion_xgboost.png)

Confusion matrix menunjukkan prediksi yang benar pada diagonal utama dan kesalahan di luar diagonal. Kesalahan XGBoost yang paling sering adalah Design diprediksi sebagai Print (102 karya), sedangkan Random Forest paling sering memprediksi Print sebagai Design (267 karya). Karakteristik medium antarkategori dapat saling tumpang tindih. Baseline kelas mayoritas hanya mencapai accuracy 27,02% dan F1 macro 5,32%.

Model dan seluruh hasil evaluasi disimpan di folder `artifacts/`, sehingga website dapat digunakan tanpa training ulang.

### 5. Prediksi melalui website

Pengguna memilih model, memasukkan informasi katalog karya, kemudian menekan tombol **Klasifikasikan karya**. Data input diproses dengan transformasi yang sama seperti saat training. Model menampilkan kategori prediksi dan skor untuk setiap kategori. Pengguna juga dapat mencoba contoh yang berasal dari test set.

## Fitur Website

| Halaman | Fungsi |
|---|---|
| Beranda | Pengenalan proyek, statistik koleksi, dan delapan kategori |
| Dataset | Distribusi kelas, data kosong, dan proses preprocessing |
| Model | Perbandingan performa dan log training |
| Evaluasi | Confusion matrix dan classification report |
| Prediksi | Input manual atau contoh test set |
| Tentang | Sumber dataset, tujuan, dan batasan aplikasi |

## Teknologi yang Digunakan

| Teknologi | Fungsi |
|---|---|
| Python 3.12 | Bahasa pemrograman |
| Pandas dan NumPy | Pengolahan data |
| Scikit-learn | Preprocessing, Random Forest dan evaluasi |
| XGBoost | Model klasifikasi kedua |
| Matplotlib | Grafik evaluasi |
| Joblib | Penyimpanan model dan preprocessing |
| Jupyter Notebook | Training dan dokumentasi eksperimen |
| Streamlit | Antarmuka aplikasi web |
| PDM | Pengelolaan dependensi Python |

## Struktur Proyek

```text
CultureHeritage_AI/
├── app.py                          # Website Streamlit
├── CultureHeritage_Training.ipynb  # Notebook training
├── data/raw/Artworks.csv           # Dataset asli
├── src/                            # Preprocessing, training, prediksi, visualisasi
├── artifacts/                      # Model, metrik, dan grafik
├── docs/                           # Panduan demo dan deployment
├── tests/                          # Pengujian program
├── pyproject.toml                  # Konfigurasi dependensi PDM
├── pdm.lock                        # Lockfile dependensi
├── requirements.txt                # Dependensi deployment
└── README.md
```

## Menjalankan Aplikasi

Buka folder proyek di VS Code dengan Python 3.12. Jalankan perintah berikut melalui PowerShell:

```powershell
py -3.12 -m pip install --user pdm
$pythonPath = py -3.12 -c "import sys; print(sys.executable)"
py -3.12 -m pdm use -f $pythonPath
py -3.12 -m pdm install -G dev
py -3.12 -m pdm run app
```

Website akan berjalan di http://localhost:8501. Model sudah tersedia; jika ingin mengulang eksperimen, pilih kernel Python dari `.venv`, lalu Run All pada notebook. Panduan deployment tersedia di [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

## Live Demo

Tautan demo akan dicantumkan setelah deployment ke Streamlit Community Cloud. Saat ini aplikasi sudah diuji secara lokal, tetapi belum dipublikasikan.

## Kesimpulan

CultureHeritage AI menerapkan machine learning pada dataset budaya untuk mengklasifikasikan delapan jenis karya seni. Berdasarkan hasil evaluasi, XGBoost menjadi pilihan terbaik. Aplikasi memudahkan pengguna memahami karakteristik dataset, membandingkan kedua model, dan mencoba prediksi karya seni.

Model memiliki batasan: hanya mengenali delapan kategori katalog MoMA, tidak mewakili seluruh kebudayaan di dunia, dan menggunakan informasi medium yang berkaitan erat dengan target. Skor model belum dikalibrasi; sistem bukan alat penilaian keaslian karya atau pengenalan gambar.
