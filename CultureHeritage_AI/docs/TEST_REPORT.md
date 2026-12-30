# Validasi proyek
- Dataset diunduh melalui API Kaggle untuk mfrancis23/museum-of-modern-art-collection. Artworks.csv: 138.161 × 29. SHA-256 tercatat di metrics.json.
- PDM lock berhasil dihasilkan dan lolos pdm lock --check.
- Semua delapan sel kode notebook dieksekusi berurutan dengan IPython dan output tersimpan. Jupyter kernel via TCP tidak dapat dimulai di lingkungan pengujian ini karena pembatasan jaringan lokal, sehingga verifikasi dilakukan melalui IPython langsung.
- 3 unittest lulus: input, dataset nyata dan split, kedua model dan metrik.
- 6 halaman Streamlit AppTest lulus; contoh data uji diprediksi oleh kedua model. AppTest memverifikasi fungsi, bukan inspeksi visual browser.
- Aplikasi belum diuji di Windows pengguna atau deployment publik, karena memerlukan akses komputer dan akun GitHub/Streamlit pengguna.
