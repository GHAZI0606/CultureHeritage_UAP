# Deployment Streamlit Community Cloud

Pastikan semua file relevan sudah di-commit, khususnya app.py, requirements.txt, src/, artifacts/, .streamlit/config.toml, README.md, pyproject.toml, pdm.lock dan notebook. CSV asli tidak perlu dimasukkan ke GitHub karena model sudah dilatih; link sumber tetap ada. 
Gunakan Python 3.12 di Advanced settings. Jangan mengganti versi scikit-learn atau xgboost tanpa retraining karena artefak joblib dibuat menggunakan versi yang tercatat di metrics.json.
1. Buat GitHub repository kosong dan push proyek menggunakan panduan README.
2. Login https://share.streamlit.io/ dan hubungkan GitHub.
3. Pilih proyek, branch main, file app.py.
4. Deploy, lalu coba keenam halaman dan prediksi data uji.
5. Masukkan URL aplikasi ke README dan spreadsheet modul; commit/push perubahan README.
6. Jika gagal, cek log Cloud. Pastikan tiga joblib dan metrics.json tersedia di repository dan requirements.txt terpasang.
