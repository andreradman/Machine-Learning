# Klasifikasi Risiko Penyakit Asma dengan Machine Learning
**Mini Project End-to-End (CRISP-DM) – Modul Machine Learning Bab 14**

---

## 1. Pendahuluan

**Latar belakang.** Asma adalah penyakit saluran napas kronis yang sering terlambat terdiagnosis karena gejalanya (mengi, sesak, batuk) mirip kondisi lain dan pemeriksaan spirometri tidak selalu tersedia di fasilitas primer. Keterlambatan meningkatkan risiko serangan berat dan beban biaya kesehatan.

**Tujuan.** Membangun model klasifikasi yang memprediksi kemungkinan seorang pasien terdiagnosis asma dari profil, riwayat medis, dan gejala klinis, lalu menyajikannya dalam aplikasi web sederhana untuk skrining awal.

**Rumusan masalah bisnis/klinis.**
1. Faktor apa yang paling berkaitan dengan diagnosis asma?
2. Algoritma mana (Logistic Regression, Decision Tree, Random Forest, Gradient Boosting) yang memberi keseimbangan terbaik antara F1-Score dan interpretability?
3. Bagaimana model dapat dipakai tenaga medis non-teknis?

**Metrik keberhasilan.** F1-Score (utama), Recall (prioritas skrining), Precision, ROC-AUC, dan Skor Gabungan (F1 CV + interpretability).

---

## 2. Tinjauan Data

- **Sumber:** Kaggle – *Asthma Disease Dataset* (`asthma_disease_data.csv`), data pasien sintetis ±2.392 baris. Target: `Diagnosis` (0 = tidak asma, 1 = asma).
- **Kolom dihapus:** `PatientID`, `DoctorInCharge` (non-prediktif).
- **Deskripsi fitur:**

| Kelompok | Fitur |
|---|---|
| Demografi & gaya hidup | Age, Gender, Ethnicity, EducationLevel, BMI, Smoking, PhysicalActivity, DietQuality, SleepQuality |
| Lingkungan | PollutionExposure, PollenExposure, DustExposure |
| Riwayat medis & alergi | PetAllergy, FamilyHistoryAsthma, HistoryOfAllergies, Eczema, HayFever, GastroesophagealReflux |
| Gejala & fungsi paru | LungFunctionFEV1, LungFunctionFVC, Wheezing, ShortnessOfBreath, ChestTightness, Coughing, NighttimeSymptoms, ExerciseInduced |

- **Hasil EDA awal:**
  - Ukuran data: 2.392 baris, setelah kolom ID/non-prediktif dibuang tersisa 27 kolom (termasuk target).
  - Missing value: **tidak ada**.
  - Outlier IQR: **0** pada seluruh 10 fitur kontinu (sesuai sifat data sintetis).
  - Distribusi target: 2.268 tidak asma vs **124 asma (5,2%)**, rasio **18,3 : 1** → sangat timpang.
  - **Uji kewajaran klinis pada data:** proporsi pasien asma menurut jumlah gejala respiratorik (0–6 dari: mengi, sesak napas, dada sesak, batuk, gejala malam, gejala saat olahraga):

    | Jumlah gejala | 0 | 1 | 2 | 3 | 4 | 5 | 6 |
    |---|---|---|---|---|---|---|---|
    | Jumlah pasien | 27 | 150 | 432 | 696 | 673 | 359 | 55 |
    | Proporsi asma | 7,4% | 3,3% | 7,6% | 4,5% | 4,2% | 5,8% | 7,3% |

    Secara klinis proporsi asma seharusnya naik seiring bertambahnya gejala. Pada data ini polanya **datar dan acak** di sekitar rata-rata 5,2% (pasien tanpa gejala 7,4% vs pasien dengan 6 gejala 7,3%; pasien dengan 1 gejala justru terendah, 3,3%). Dengan demikian dataset tidak memuat hubungan gejala–diagnosis yang dapat dipelajari model.
  - Korelasi dengan target: **sangat lemah** untuk semua fitur (|r| maksimum 0,054). Sepuluh teratas: ExerciseInduced +0,054, ChestTightness −0,039, LungFunctionFVC +0,030, Wheezing +0,027, DustExposure −0,026, Coughing −0,024, LungFunctionFEV1 +0,023, GastroesophagealReflux +0,023, NighttimeSymptoms −0,022, Smoking −0,019. Beberapa gejala (ChestTightness, Coughing, NighttimeSymptoms) bahkan berkorelasi negatif, yang tidak masuk akal secara klinis dan mengindikasikan data sintetis tanpa sinyal kuat.

---

## 3. Metodologi

**Preprocessing**
- *Missing value:* `SimpleImputer` (median numerik, modus kategorikal) di dalam Pipeline.
- *Outlier:* winsorizing batas IQR (Q1 − 1,5·IQR, Q3 + 1,5·IQR), batas dihitung **hanya dari data latih** lalu disimpan untuk deployment.
- *Imbalance:* **SMOTE** (`imblearn`, `random_state=42`) di dalam `imblearn.Pipeline` setelah preprocessing, sehingga oversampling hanya diterapkan pada data latih tiap fold CV (tanpa kebocoran ke data validasi) dan tidak dijalankan saat prediksi. Catatan: SMOTE pada fitur hasil one-hot menghasilkan nilai pecahan; `SMOTENC` dapat dicoba sebagai pengembangan.
- *Feature engineering (relevan klinis):* `Skor_Gejala` (0–6), `Skor_Alergi` (0–5), `Skor_Paparan` (rerata 3 paparan), `Rasio_FEV1_FVC` (< 0,70 menandakan hambatan aliran napas), `BMI_Kategori` (Kurus/Normal/Berlebih/Obesitas).
- *Encoding & scaling:* `ColumnTransformer` – `StandardScaler` (numerik/biner) dan `OneHotEncoder(handle_unknown="ignore")` (kategorikal).
- *Split:* 80:20, `stratify=y`, `random_state=42`.

**Algoritma:** Logistic Regression, Decision Tree, Random Forest, Gradient Boosting.

**Tuning & evaluasi:** `StratifiedKFold(5, shuffle=True, random_state=42)` + `RandomizedSearchCV(n_iter=10, scoring="f1", random_state=42)`, protokol identik untuk semua model. Evaluasi akhir pada data uji.

---

## 4. Hasil dan Pembahasan

**4.1 Tabel perbandingan model**

| Model | F1 CV | F1 Test | Recall | Precision | ROC-AUC | Interpretability (1–5) | Skor Gabungan |
|---|---|---|---|---|---|---|---|
| Decision Tree | 0,083 | 0,110 | 0,20 | 0,076 | 0,585 | 5 | **0,358** |
| Logistic Regression | 0,094 | 0,174 | 0,76 | 0,098 | 0,686 | 4 | 0,306 |
| Random Forest | 0,017 | 0,000 | 0,00 | 0,000 | 0,617 | 3 | 0,192 |
| Gradient Boosting | 0,000 | 0,000 | 0,00 | 0,000 | 0,600 | 2 | 0,120 |

*Catatan: data uji hanya memuat 25 kasus asma sehingga metrik uji sangat fluktuatif. Gradient Boosting dan Random Forest praktis tidak memprediksi satu pun kasus asma pada ambang 0,5 (Recall 0,00).*

Hyperparameter terbaik hasil `RandomizedSearchCV`: Logistic Regression (`C=10`, `penalty=l2`, `solver=liblinear`); Decision Tree (`max_depth=3`, `min_samples_leaf=1`, `criterion=gini`); Random Forest (`n_estimators=200`, `max_depth=5`, `min_samples_leaf=4`); Gradient Boosting (`n_estimators=100`, `max_depth=2`, `learning_rate=0.05`, `subsample=1.0`).

**4.2 Skor Gabungan dan pemilihan model**
Skor Gabungan = (0,7 × F1_CV) + (0,3 × Interpretability / 5).
- Decision Tree: (0,7 × 0,083) + (0,3 × 5/5) = 0,058 + 0,300 = **0,358**
- Logistic Regression: (0,7 × 0,094) + (0,3 × 4/5) = 0,066 + 0,240 = 0,306
- Random Forest: (0,7 × 0,017) + (0,3 × 3/5) = 0,012 + 0,180 = 0,192
- Gradient Boosting: (0,7 × 0,000) + (0,3 × 2/5) = 0,000 + 0,120 = 0,120

Model terpilih menurut rumus: **Decision Tree** (0,358).

*Justifikasi teknis:* semua F1 CV rendah (0,00–0,09) sehingga selisih skor didominasi suku interpretability (0,300 vs kontribusi F1 hanya 0,058 pada Decision Tree). Decision Tree unggul karena interpretability tertinggi, bukan karena kinerja prediksi; ROC-AUC 0,585 hanya sedikit di atas tebakan acak (0,5).

*Justifikasi medis:* aturan keputusan pohon dapat ditelusuri dan diverifikasi dokter, yang menjadi nilai utama pada skenario ini. Namun Recall hanya 0,20, sehingga sebagian besar pasien asma terlewat.

*Catatan pembanding:* Logistic Regression berada di urutan kedua (selisih skor hanya 0,052, seluruhnya berasal dari 1 poin interpretability) dan lebih baik pada F1 CV (0,094), F1 Test (0,174), Recall (0,76), dan ROC-AUC (0,686). Untuk tujuan skrining yang memprioritaskan Recall, Logistic Regression secara klinis lebih sesuai dan layak menjadi model alternatif. Pemilihan ini bergantung pada bobot skema (70:30) yang harus disepakati dengan pemangku kepentingan.

**4.3 Analisis metrik – dampak kesalahan**
- Confusion matrix Decision Tree (data uji 479 pasien): **TN = 393, FP = 61, FN = 20, TP = 5**.
- **False Negative (20 dari 25 pasien asma terlewat)** adalah kesalahan paling berbahaya: terapi terlambat dan risiko serangan akut. Karena itu Recall menjadi prioritas skrining, dan nilai 0,20 menunjukkan model belum layak sebagai alat skrining.
- **False Positive (61 pasien sehat ditandai berisiko)** berdampak lebih ringan (pemeriksaan spirometri tambahan), tetapi dengan Precision 0,076 hanya sekitar 1 dari 13 pasien yang ditandai benar-benar asma.
- Akurasi 0,83 **menyesatkan**: model yang selalu menebak "tidak asma" akan mencapai 94,8% (454/479).
- Saran: turunkan ambang probabilitas untuk menaikkan Recall, atau gunakan Logistic Regression yang sudah mencapai Recall 0,76 (dengan konsekuensi Precision rendah, 0,098).

**4.4 Interpretasi feature importance (Decision Tree)**
Importance didominasi fitur demografis: `EducationLevel_2` (sekitar 0,7), `BMI_Kategori_Berlebih`, `Ethnicity_3`, dan `Gender_0`. Gejala klinis dan fungsi paru (`Skor_Gejala`, `Rasio_FEV1_FVC`, `Skor_Alergi`) hampir tidak berkontribusi. Secara klinis ini tidak masuk akal: tingkat pendidikan bukan penyebab asma. Pola ini kemungkinan **kebetulan statistik (spurious)** akibat data sintetis tanpa sinyal kuat, bukan temuan medis. Importance hanya menunjukkan asosiasi, bukan kausalitas.

---

## 5. Deployment

**Alur:** Data → Pipeline → Training & Tuning → Model terbaik → `joblib.dump` → `app.py` (`joblib.load`) → input pengguna → fitur turunan dihitung otomatis → `predict_proba` → kartu risiko.

**Cara menjalankan:** `pip install -r requirements.txt` → letakkan `model_terbaik.pkl` di folder yang sama → `streamlit run app.py`. Gunakan versi scikit-learn yang sama dengan saat training (tercetak di akhir skrip).

**Screenshot yang perlu diambil:**
1. Halaman awal + sidebar (tombol contoh pasien dan dropdown *Pilih Model ML*, Decision Tree sebagai pilihan utama).
2. Tab 1 – Profil & Gaya Hidup.
3. Tab 2 – Riwayat Medis & Alergi.
4. Tab 3 – Gejala Klinis & spirometri.
5. Hasil **Risiko Tinggi** (kartu merah, probabilitas, faktor pemicu).
6. Hasil **Risiko Rendah** (kartu hijau).
7. Hasil dengan model **Logistic Regression** dipilih dari dropdown, untuk contoh Risiko Tinggi dan Risiko Rendah (dua screenshot).
8. Terminal saat `streamlit run app.py` (bukti dijalankan lokal) dan, jika ada, URL Streamlit Community Cloud.

**Temuan uji aplikasi (uji kewajaran klinis):** dua contoh pasien diuji pada dua model yang dipilih lewat dropdown *Pilih Model ML* di sidebar (Decision Tree sebagai pilihan utama, dan Logistic Regression sebagai pembanding).
- *Decision Tree (model terpilih):* contoh Risiko Tinggi (6 gejala, rasio FEV1/FVC 0,56, BMI 31) dan Risiko Rendah (tanpa gejala, rasio 0,83) sama-sama menghasilkan **Risiko Sedang, 35,0%**. Pohon berkedalaman 3 hanya menghasilkan beberapa nilai probabilitas dan terutama memakai fitur demografis (lihat 4.4).
- *Logistic Regression (alternatif):* contoh Risiko Tinggi menghasilkan **13,7% (Risiko Rendah)** dan contoh Risiko Rendah menghasilkan **69,3% (Risiko Tinggi)**, yaitu **berlawanan dengan logika klinis**.

Interpretasi: model hanya mempelajari pola yang ada pada data, dan uji pada data (Bagian 2) menunjukkan proporsi asma tidak naik seiring jumlah gejala (3,3%–7,6% secara acak), sehingga hasil terbalik tersebut berasal dari data, bukan dari kesalahan implementasi. Dataset ini sintetis dengan korelasi fitur–diagnosis sangat lemah (maksimum 0,054) dan beberapa gejala berkorelasi negatif (ChestTightness −0,039, Coughing −0,024, NighttimeSymptoms −0,022), sehingga model tidak dapat memberi prediksi yang bermakna secara klinis. Hal ini sejalan dengan ROC-AUC rendah (0,585–0,686). Aplikasi memuat keempat model dan pengguna dapat memilihnya di sidebar, dengan Decision Tree (model terpilih menurut Skor Gabungan) sebagai pilihan utama; aplikasi juga menampilkan catatan keterbatasan di halaman utama, dan berfungsi sebagai demonstrasi alur deployment, bukan alat diagnosis. Penggunaan nyata memerlukan data klinis sungguhan.

**Lapisan penilaian klinis berbasis aturan:** karena keluaran model tidak sejalan dengan logika klinis, aplikasi menampilkan penilaian klinis berbasis aturan sebagai kartu utama (transparan dan terpisah dari model) dan prediksi model ML sebagai kartu eksperimental di bawahnya, dengan skor ilustratif maksimum 13 poin: 1 poin per gejala respiratorik (maks 6), 3 poin bila rasio FEV1/FVC < 0,70, 1 poin riwayat asma keluarga, 1 poin bila ada riwayat alergi/eksim/hay fever/alergi hewan, 1 poin merokok, 1 poin bila rerata paparan polusi–serbuk sari–debu ≥ 7. Kategori: ≥ 8 Tinggi, 4–7 Sedang, < 4 Rendah. Jika prediksi model dan penilaian aturan berselisih dua tingkat (Tinggi vs Rendah), aplikasi menampilkan peringatan. *Bobot skor bersifat ilustratif untuk keperluan demonstrasi, bukan instrumen klinis tervalidasi.*

**Penjelasan alur aplikasi:** pengguna memilih contoh pasien atau mengisi manual → klik *Prediksi Risiko* → aplikasi menyusun DataFrame dengan urutan kolom yang sama seperti saat training, menerapkan winsorizing + feature engineering identik, lalu pipeline menghasilkan probabilitas → ditampilkan sebagai kartu risiko (Rendah < 25%, Sedang 25–50%, Tinggi ≥ 50%) beserta daftar faktor pemicu berbasis aturan klinis dari input.

---

## 6. Kesimpulan

- **Temuan utama:** pipeline CRISP-DM end-to-end berhasil dibangun dan dideploy. Empat algoritma dibandingkan secara adil; Decision Tree terpilih berdasarkan Skor Gabungan (0,358), dengan F1 Test 0,110, Recall 0,20, dan ROC-AUC 0,585. Logistic Regression menjadi alternatif dengan Recall 0,76 dan ROC-AUC 0,686. Seluruh model berkinerja rendah, dan fitur yang dianggap penting bersifat demografis, bukan klinis.
- **Keterbatasan:**
  - Skor klinis berbasis aturan di aplikasi memakai bobot ilustratif yang belum divalidasi secara klinis.
  - Uji kewajaran gagal: Decision Tree memberi probabilitas sama (35,0%) untuk pasien berisiko tinggi dan rendah, sedangkan Logistic Regression memberi hasil terbalik (13,7% vs 69,3%). Keluaran model tidak boleh dipakai untuk keputusan klinis.
  - **Sinyal prediktif dataset sangat lemah** (korelasi fitur–target maksimum 0,054), sehingga kinerja model rendah pada semua algoritma; hasil tidak layak untuk keputusan klinis.
  - Data sintetis; performa belum tentu mewakili populasi nyata.
  - Kelas sangat timpang, jumlah kasus positif kecil → estimasi metrik tidak stabil.
  - Tidak ada validasi eksternal/klinis; ambang 0,5 belum dioptimalkan untuk Recall.
  - Faktor pemicu di aplikasi berbasis aturan sederhana, bukan penjelasan model (bukan SHAP).
- **Saran pengembangan:** uji SMOTE/ambang keputusan, tambah SHAP, kalibrasi probabilitas, validasi pada data klinis nyata, deploy ke Streamlit Community Cloud, pertimbangkan Flask/API untuk integrasi sistem rumah sakit.
- Aplikasi ini alat bantu skrining, **bukan** pengganti diagnosis dokter.

---
---

# Outline Slide Presentasi (10–15 menit, audiens non-teknis)

| # | Slide | Poin inti | Waktu |
|---|---|---|---|
| 1 | Judul | Deteksi Risiko Asma Berbasis AI; nama, tim, tanggal | 0:30 |
| 2 | Masalah | Asma sering terlambat terdeteksi; dampak: serangan berat & biaya tinggi; 1 statistik/ilustrasi | 1:30 |
| 3 | Tujuan & manfaat | Alat skrining cepat untuk tenaga medis; prioritaskan pasien yang perlu uji lanjut | 1:00 |
| 4 | Data | Kaggle, ±2.400 pasien, 3 kelompok informasi (profil, riwayat, gejala); satu temuan EDA (kasus asma jauh lebih sedikit) | 1:30 |
| 5 | Alur kerja ringkas | Diagram: Data → Bersihkan → Latih 4 model → Pilih terbaik → Aplikasi | 1:30 |
| 6 | Cara memilih model | 4 model dibandingkan adil (5-fold CV); skor gabungan = akurasi + kemudahan dipahami; analogi "dokter lebih percaya model yang bisa dijelaskan" | 1:30 |
| 7 | Hasil | Satu tabel/grafik sederhana; model terpilih & alasan; Recall = berapa pasien asma yang tertangkap | 2:00 |
| 8 | Faktor terpenting | 5 faktor teratas dalam bahasa awam (gejala malam, fungsi paru, alergi, dst.) | 1:00 |
| 9 | **Demo langsung** | (a) klik *Contoh Risiko Tinggi* → Prediksi → tunjukkan kartu model, kartu penilaian klinis aturan, dan faktor pemicu; (b) *Contoh Risiko Rendah*; (c) bandingkan kartu penilaian klinis (aturan) dengan kartu model ML eksperimental; (d) jelaskan bahwa model terpilih kurang sensitif terhadap input karena data sintetis | 3:00 |
| 10 | Keterbatasan & etika | Data sintetis, bukan diagnosis, perlu validasi klinis; kesalahan negatif palsu paling berbahaya | 1:00 |
| 11 | Rencana lanjutan & penutup | Validasi data nyata, optimasi ambang, deploy online; ringkasan 3 poin; tanya jawab | 1:00 |

**Saran untuk demo (slide 9–10):** tampilkan hasil apa adanya dan jelaskan secara terbuka bahwa dataset sintetis menyebabkan model tidak sejalan dengan logika klinis; tunjukkan catatan keterbatasan di halaman utama dan tabel diagnostik data sebagai bukti kritis terhadap hasil. Nilai proyek ada pada alur CRISP-DM dan deployment, bukan pada akurasi klinis.

**Skenario cadangan demo:** siapkan screenshot hasil (slide 9) bila internet/aplikasi bermasalah. Hindari istilah teknis (F1, CV, hyperparameter) di slide utama; simpan di slide lampiran untuk tanya jawab.