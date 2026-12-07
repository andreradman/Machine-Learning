MINI PROJECT: KLASIFIKASI RISIKO PENYAKIT ASMA (CRISP-DM, Bab 14)

ISI PAKET
- notebook_training.py / notebook_training.ipynb : training & evaluasi (pilih salah satu)
- app.py                                         : aplikasi Streamlit
- requirements.txt                               : daftar library
- .streamlit/config.toml                         : tema terang
- laporan_dan_presentasi.md                      : draf laporan ilmiah + outline presentasi

CARA MENJALANKAN (Mac/Linux, dari folder proyek)
1. Taruh asthma_disease_data.csv di folder ini.
2. python3 -m venv venv && source venv/bin/activate
3. pip install -r requirements.txt
4. python notebook_training.py        -> menghasilkan model_terbaik.pkl (tutup jendela grafik bila muncul)
5. streamlit run app.py               -> buka http://localhost:8501 / https://skrining-asma.streamlit.app

CATATAN
- Dataset Kaggle ini sintetis dan tidak memuat pola gejala-asma (lihat laporan, Bagian 2), sehingga
  model ML dapat bertentangan dengan logika klinis. Aplikasi menampilkan peringatan untuk kasus ini.
- Gunakan versi scikit-learn yang sama saat training dan menjalankan aplikasi.
