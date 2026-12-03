# -*- coding: utf-8 -*-
"""Mini Project CRISP-DM: Klasifikasi Risiko Penyakit Asma
Jalankan di Google Colab (sel per blok '# %%') atau lokal: python notebook_training.py
Dataset: asthma_disease_data.csv (Kaggle - Asthma Disease Dataset)
"""
# %% 0. Import & konfigurasi
import os, sys, subprocess, warnings
import numpy as np
import pandas as pd
import joblib
import sklearn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (f1_score, recall_score, precision_score, roc_auc_score,
                             ConfusionMatrixDisplay, classification_report)
try:
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE
except ImportError:  # pasang otomatis bila belum ada (lokal)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "imbalanced-learn"])
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")
SEED = 42
FILE = "asthma_disease_data.csv"
TARGET = "Diagnosis"
DROP_COLS = ["PatientID", "DoctorInCharge"]

KONTINU = ["Age", "BMI", "PhysicalActivity", "DietQuality", "SleepQuality",
           "PollutionExposure", "PollenExposure", "DustExposure",
           "LungFunctionFEV1", "LungFunctionFVC"]
BINER = ["Smoking", "PetAllergy", "FamilyHistoryAsthma", "HistoryOfAllergies", "Eczema",
         "HayFever", "GastroesophagealReflux", "Wheezing", "ShortnessOfBreath",
         "ChestTightness", "Coughing", "NighttimeSymptoms", "ExerciseInduced"]
KATEGORIK = ["Gender", "Ethnicity", "EducationLevel", "BMI_Kategori"]
TURUNAN = ["Skor_Gejala", "Skor_Alergi", "Skor_Paparan", "Rasio_FEV1_FVC"]
GEJALA = ["Wheezing", "ShortnessOfBreath", "ChestTightness", "Coughing",
          "NighttimeSymptoms", "ExerciseInduced"]
ALERGI = ["PetAllergy", "HistoryOfAllergies", "Eczema", "HayFever", "FamilyHistoryAsthma"]
PAPARAN = ["PollutionExposure", "PollenExposure", "DustExposure"]


# %% 1. Fungsi bersama (SALIN IDENTIK ke app.py)
def tambah_fitur(df, bounds=None):
    """Winsorizing IQR (bounds dari data latih) + feature engineering klinis."""
    df = df.copy()
    if bounds:
        for c, (lo, hi) in bounds.items():
            if c in df.columns:
                df[c] = df[c].clip(lo, hi)
    df["Skor_Gejala"] = df[GEJALA].sum(axis=1)                 # 0-6
    df["Skor_Alergi"] = df[ALERGI].sum(axis=1)                 # 0-5
    df["Skor_Paparan"] = df[PAPARAN].mean(axis=1)              # 0-10
    df["Rasio_FEV1_FVC"] = df["LungFunctionFEV1"] / df["LungFunctionFVC"].replace(0, np.nan)
    df["BMI_Kategori"] = pd.cut(df["BMI"], [-np.inf, 18.5, 25, 30, np.inf],
                                labels=["Kurus", "Normal", "Berlebih", "Obesitas"]).astype(object)
    for c in ["Gender", "Ethnicity", "EducationLevel"]:
        df[c] = df[c].astype(object)
    return df


def muat_data():
    if os.path.exists(FILE):
        return pd.read_csv(FILE)
    try:  # Google Colab
        from google.colab import files
        print(f"Upload {FILE}")
        up = files.upload()
        return pd.read_csv(next(iter(up)))
    except ImportError:
        raise FileNotFoundError(f"Letakkan {FILE} di folder yang sama dengan skrip ini.")


def ringkas_outlier(d, cols):
    rows = []
    for c in cols:
        q1, q3 = d[c].quantile([.25, .75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        rows.append((c, int(((d[c] < lo) | (d[c] > hi)).sum()), round(lo, 2), round(hi, 2)))
    return pd.DataFrame(rows, columns=["Fitur", "Jml_Outlier", "Batas_Bawah", "Batas_Atas"])


# %% 2. Data Understanding (EDA ringkas)
df = muat_data()
df.columns = df.columns.str.strip()
df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
# Validasi skema: beri pesan jelas bila nama kolom CSV berbeda
_wajib = set(KONTINU + BINER + ["Gender", "Ethnicity", "EducationLevel", TARGET])
_hilang = sorted(_wajib - set(df.columns))
if _hilang:
    raise KeyError(f"Kolom tidak ditemukan di CSV: {_hilang}\nKolom tersedia: {list(df.columns)}\n"
                   "Sesuaikan daftar KONTINU/BINER/KATEGORIK/TARGET di bagian atas skrip.")
print("Shape:", df.shape)
mv = df.isna().sum()
print("Missing value:\n", mv[mv > 0] if mv.sum() else "Tidak ada missing value")
print("\nOutlier (IQR):\n", ringkas_outlier(df, KONTINU).to_string(index=False))

vc = df[TARGET].value_counts()
rasio = vc.max() / vc.min()
print(f"\nDistribusi target:\n{vc}\nRasio kelas mayoritas:minoritas = {rasio:.1f}:1")

X_all = tambah_fitur(df.drop(columns=[TARGET]))
korelasi = (X_all.select_dtypes("number").assign(**{TARGET: df[TARGET]})
            .corr()[TARGET].drop(TARGET).sort_values(key=abs, ascending=False))
print("\nKorelasi 10 fitur teratas dengan target:\n", korelasi.head(10).round(3))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.countplot(x=TARGET, data=df, ax=ax[0]); ax[0].set_title("Distribusi Kelas Target")
korelasi.head(10).sort_values().plot.barh(ax=ax[1], color="tab:blue")
ax[1].set_title("10 Korelasi Teratas dengan Diagnosis")
plt.tight_layout(); plt.show()

# %% 3. Data Preparation
X, y = df.drop(columns=[TARGET]), df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

# Batas outlier IQR dihitung HANYA dari data latih (hindari kebocoran data)
bounds = {}
for c in KONTINU:
    q1, q3 = X_train[c].quantile([.25, .75])
    bounds[c] = (float(q1 - 1.5 * (q3 - q1)), float(q3 + 1.5 * (q3 - q1)))

X_train_fe = tambah_fitur(X_train, bounds)
X_test_fe = tambah_fitur(X_test, bounds)

NUMERIK = KONTINU + BINER + TURUNAN
prep = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), NUMERIK),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), KATEGORIK),
])

# Imbalance: SMOTE dipasang DI DALAM pipeline (setelah preprocessing) sehingga oversampling
# hanya terjadi pada fold latih saat CV dan otomatis dilewati saat predict (tanpa kebocoran data).

# %% 4. Modeling & Hyperparameter Tuning
# (estimator, ruang parameter, skor interpretability 1-5)
MODELS = {
    "Logistic Regression": (
        LogisticRegression(max_iter=2000, random_state=SEED),
        {"model__C": [0.001, 0.01, 0.1, 1, 10, 100],
         "model__penalty": ["l1", "l2"], "model__solver": ["liblinear"]}, 4),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=SEED),
        {"model__max_depth": [3, 4, 5, 6, 8, 10, None],
         "model__min_samples_leaf": [1, 2, 5, 10, 20],
         "model__criterion": ["gini", "entropy"]}, 5),
    "Random Forest": (
        RandomForestClassifier(random_state=SEED, n_jobs=-1),
        {"model__n_estimators": [100, 200, 300],
         "model__max_depth": [None, 5, 10, 15],
         "model__min_samples_leaf": [1, 2, 4]}, 3),
    "Gradient Boosting": (
        GradientBoostingClassifier(random_state=SEED),
        {"model__n_estimators": [100, 200, 300],
         "model__learning_rate": [0.01, 0.05, 0.1],
         "model__max_depth": [2, 3, 4],
         "model__subsample": [0.8, 1.0]}, 2),
}

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
terbaik, baris = {}, []
for nama, (est, params, interp) in MODELS.items():
    pipe = ImbPipeline([("prep", prep), ("smote", SMOTE(random_state=SEED)), ("model", est)])
    search = RandomizedSearchCV(pipe, params, n_iter=10, cv=skf, scoring="f1",
                                random_state=SEED, n_jobs=-1)
    search.fit(X_train_fe, y_train)
    best = search.best_estimator_
    terbaik[nama] = best
    pred = best.predict(X_test_fe)
    proba = best.predict_proba(X_test_fe)[:, 1]
    f1_cv = search.best_score_
    baris.append({
        "Model": nama, "F1_CV": f1_cv,
        "F1_Test": f1_score(y_test, pred), "Recall": recall_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, proba), "Interpretability": interp,
        "Skor_Gabungan": 0.7 * f1_cv + 0.3 * interp / 5,
    })
    print(f"{nama}: F1 CV = {f1_cv:.3f} | params = {search.best_params_}")

# %% 5. Evaluasi & pemilihan model
hasil = pd.DataFrame(baris).set_index("Model").sort_values("Skor_Gabungan", ascending=False)
print("\n=== PERBANDINGAN MODEL ===")
print(hasil.round(3).to_string())

nama_terpilih = hasil.index[0]
model_terpilih = terbaik[nama_terpilih]
r = hasil.loc[nama_terpilih]
print(f"\nModel terpilih: {nama_terpilih} (Skor Gabungan {r.Skor_Gabungan:.3f})")
print(f"Justifikasi teknis: F1 CV {r.F1_CV:.3f}, F1 Test {r.F1_Test:.3f}, ROC-AUC {r.ROC_AUC:.3f}; "
      f"interpretability {int(r.Interpretability)}/5.")
print(f"Justifikasi medis : Recall {r.Recall:.3f} -> proporsi pasien asma yang tertangkap skrining; "
      "False Negative (kasus terlewat) lebih berbahaya daripada False Positive (rujukan uji lanjut).")
print("\n", classification_report(y_test, model_terpilih.predict(X_test_fe),
                                  target_names=["Tidak Asma", "Asma"], zero_division=0))

# Confusion matrix & feature importance
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ConfusionMatrixDisplay.from_estimator(model_terpilih, X_test_fe, y_test,
                                      display_labels=["Tidak Asma", "Asma"],
                                      cmap="Blues", ax=ax[0])
ax[0].set_title(f"Confusion Matrix - {nama_terpilih}")

nama_fitur = [n.split("__", 1)[1] for n in model_terpilih.named_steps["prep"].get_feature_names_out()]
est = model_terpilih.named_steps["model"]
nilai = est.feature_importances_ if hasattr(est, "feature_importances_") else np.abs(est.coef_[0])
importance = pd.Series(nilai, index=nama_fitur).sort_values(ascending=False)
importance.head(15).sort_values().plot.barh(ax=ax[1], color="tab:green")
ax[1].set_title("15 Feature Importance Teratas")
plt.tight_layout(); plt.show()

# %% 6. Serialisasi (pipeline lengkap + metadata untuk deployment)


def hitung_importance(pipe):
    nm = [n.split("__", 1)[1] for n in pipe.named_steps["prep"].get_feature_names_out()]
    e = pipe.named_steps["model"]
    v = e.feature_importances_ if hasattr(e, "feature_importances_") else np.abs(e.coef_[0])
    return pd.Series(v, index=nm).sort_values(ascending=False)


joblib.dump({
    "pipeline": model_terpilih,            # ColumnTransformer + model terbaik
    "bounds": bounds,                       # batas winsorizing IQR dari data latih
    "fitur_input": list(X.columns),         # urutan kolom mentah (sebelum FE)
    "nama_model": nama_terpilih,
    "importance": importance.head(15).to_dict(),
    "semua_model": terbaik,                 # keempat pipeline (untuk pilihan model di aplikasi)
    "importance_semua": {n: hitung_importance(pp).head(15).to_dict() for n, pp in terbaik.items()},
    "metrik": hasil[["F1_CV", "F1_Test", "Recall", "Precision", "ROC_AUC", "Skor_Gabungan"]]
              .round(3).to_dict("index"),
    "sklearn_version": sklearn.__version__,
}, "model_terbaik.pkl")
print(f"model_terbaik.pkl tersimpan (scikit-learn {sklearn.__version__})")

try:  # Colab: unduh otomatis
    from google.colab import files
    files.download("model_terbaik.pkl")
except ImportError:
    pass
