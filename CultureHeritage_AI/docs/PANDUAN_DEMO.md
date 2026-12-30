# Panduan demo UAP — CultureHeritage AI

## Pembukaan
Saya Erwin Susilowanto, NIM 202510370110013. Proyek saya CultureHeritage AI, klasifikasi karya seni berdasarkan metadata katalog MoMA. Tema budaya karena karya seni merupakan bagian dari ekspresi kebudayaan. Dataset tabular berasal dari Kaggle, terdiri atas 138.161 baris dan 29 kolom, sehingga memenuhi ketentuan modul.

## Urutan demo
1. Buka Beranda. Tunjukkan 8 kategori dan data bersih 91.190.
2. Buka Dataset. Tunjukkan perbandingan raw dan clean, distribusi kelas, missing value, dan split.
3. Buka Model. Jelaskan RF vs XGBoost secara sederhana, tunjukkan empat percobaan tuning dan hasil.
4. Buka Evaluasi. Tunjukkan confusion matrix dan classification report. Jelaskan bahwa XGBoost dipilih berdasarkan F1 macro validation.
5. Buka Prediksi. Pilih contoh data uji, klik Klasifikasikan karya, dan bandingkan label aktual dengan prediksi. Coba input manual menggunakan medium 'oil on canvas', kebangsaan 'French', tinggi 60 cm, lebar 80 cm, tahun 1950. Hasil manual adalah prediksi, bukan label sebenarnya.
6. Tunjukkan notebook, source code, README, GitHub dan URL live demo (setelah deploy).

## Pertanyaan yang mungkin ditanyakan
| Pertanyaan | Jawaban sederhana |
|---|---|
| Apa itu tabular? | Data tabel. Satu baris mewakili karya, satu kolom mewakili karakteristik. |
| Apa targetnya? | Classification, yaitu kategori asli dari katalog. |
| Mengapa memilih 8 kelas? | Memperjelas ruang lingkup kategori karya seni dan menghindari kelas arsip serta kategori sangat kecil. |
| Apa itu preprocessing? | Persiapan data agar model mudah membaca, misalnya membersihkan data kosong dan mengubah teks jadi angka. |
| TF-IDF? | Mengubah kata-kata dalam medium menjadi angka berdasarkan frekuensi dan kekhususan kata di kumpulan data. |
| One-hot encoding? | Mengubah kategori seperti nationality menjadi indikator angka. |
| Median imputation? | Mengisi ukuran yang tidak diketahui dengan median data train. Indikator missing membantu model mengetahui nilai awal yang kosong. |
| Kenapa tidak memakai Department? | Department berkaitan sangat dekat dengan klasifikasi dan bisa memberikan jalan pintas; ID juga bukan ciri karya. |
| Mengapa split 80/10/10? | Train belajar; validation memilih parameter terbaik; test menilai model pada data yang belum dilihat. |
| Random Forest? | Banyak pohon keputusan, hasilnya dikombinasikan. |
| XGBoost? | Pohon dibuat berurutan untuk memperbaiki kesalahan model sebelumnya. |
| Hyperparameter? | Pengaturan sebelum model belajar, seperti kedalaman/jumlah pohon. |
| Accuracy? | Persentase prediksi yang benar dari semua data uji. |
| Precision? | Dari yang diprediksi sebagai sebuah kelas, berapa yang benar. |
| Recall? | Dari semua anggota kelas yang sebenarnya, berapa yang berhasil ditemukan. |
| F1? | Nilai gabungan precision dan recall; tinggi jika keduanya baik. Macro merata-ratakan setiap kelas. |
| Confusion matrix? | Tabel aktual vs prediksi; diagonal benar, sisi lain salah. |
| Kenapa XGBoost terbaik? | Macro F1 validation 88,97% vs 81,37%; test accuracy 93,60%, F1 macro 89,61%. |
| Apa kelemahannya? | Terbatas delapan kelas dan data MoMA. Medium dekat dengan jenis karya. Data tanpa informasi sering sulit. Tidak bisa menilai keaslian atau memprediksi dari gambar. |
| Jika input di luar kelas? | Model masih dapat memberikan salah satu dari delapan kelas; skor rendah memberi peringatan, tetapi bukan penolakan OOD yang pasti. |
| Apa peran Streamlit? | Membuat antarmuka pengguna bagi model Python dan menyajikan hasil analisis. |
| Apa PDM? | Mengelola paket dan lingkungan Python menggunakan pyproject.toml serta pdm.lock. |

## Checklist modul UAP
- [x] Tema Culture, dataset tabular Kaggle >=20.000 data dan >=12 kolom.
- [x] Python 3.12, notebook .ipynb, PDM dan Streamlit.
- [x] Dua model dari daftar contoh untuk tabular: Random Forest dan XGBoost.
- [x] Training aktual, tuning, evaluasi grafik/tabel dan analisis.
- [x] Model dan preprocessing tersimpan, aplikasi enam halaman.
- [x] Dokumentasi instalasi, model dan evaluasi.
- [x] Tes lokal data, model, seluruh halaman dan prediksi.
- [ ] Pastikan topik tidak digunakan mahasiswa lain di spreadsheet.
- [ ] Upload GitHub milik mahasiswa.
- [ ] Deploy di Streamlit Community Cloud; uji live demo.
- [ ] Masukkan tautan GitHub dan live demo ke spreadsheet, siap demonstrasi.

**Penting:** PDM lock sudah dibuat; setelah ekstrak lakukan instalasi di VS Code, lalu pilih kernel .venv. Hasil training yang disertakan merupakan hasil aktual, bukan nilai yang ditetapkan manual.
