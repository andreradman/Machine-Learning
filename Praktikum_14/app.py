# app.py -> streamlit run app.py
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Deteksi Risiko Asma", layout="wide")

# Folder tempat app.py berada (agar model ditemukan saat deploy di Streamlit Cloud)
BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "model_terbaik.pkl"

# ---------- Konstanta & fungsi (IDENTIK dengan notebook_training.py) ----------
GEJALA = [
    "Wheezing",
    "ShortnessOfBreath",
    "ChestTightness",
    "Coughing",
    "NighttimeSymptoms",
    "ExerciseInduced",
]
ALERGI = [
    "PetAllergy",
    "HistoryOfAllergies",
    "Eczema",
    "HayFever",
    "FamilyHistoryAsthma",
]
PAPARAN = ["PollutionExposure", "PollenExposure", "DustExposure"]


def tambah_fitur(df: pd.DataFrame, bounds: dict | None = None) -> pd.DataFrame:
    """Winsorizing IQR (dari data latih) + feature engineering klinis."""
    df = df.copy()
    if bounds:
        for c, (lo, hi) in bounds.items():
            if c in df.columns:
                df[c] = df[c].clip(lo, hi)
    df["Skor_Gejala"] = df[GEJALA].sum(axis=1)
    df["Skor_Alergi"] = df[ALERGI].sum(axis=1)
    df["Skor_Paparan"] = df[PAPARAN].mean(axis=1)
    df["Rasio_FEV1_FVC"] = df["LungFunctionFEV1"] / df["LungFunctionFVC"].replace(0, np.nan)
    df["BMI_Kategori"] = pd.cut(
        df["BMI"],
        [-np.inf, 18.5, 25, 30, np.inf],
        labels=["Kurus", "Normal", "Berlebih", "Obesitas"],
    ).astype(object)
    for c in ["Gender", "Ethnicity", "EducationLevel"]:
        df[c] = df[c].astype(object)
    return df


@st.cache_resource
def muat_model() -> dict:
    return joblib.load(MODEL_PATH)


try:
    bundle = muat_model()
except FileNotFoundError:
    st.error(
        "File `model_terbaik.pkl` tidak ditemukan. Pastikan file tersebut berada di folder "
        "yang sama dengan `app.py` di repository."
    )
    st.stop()
except Exception as err:
    st.error(
        "Gagal memuat `model_terbaik.pkl`. Kemungkinan terjadi perbedaan versi library "
        "(scikit-learn / numpy / imbalanced-learn). Jalankan ulang `notebook_training.py` "
        "di environment aktif atau sesuaikan `requirements.txt`."
    )
    st.exception(err)
    st.stop()

bounds = bundle["bounds"]
fitur_input = bundle["fitur_input"]

# Semua model hasil training (fallback ke satu model bila pkl lama tanpa 'semua_model')
SEMUA_MODEL = bundle.get("semua_model") or {bundle["nama_model"]: bundle["pipeline"]}
IMPORTANCE_SEMUA = bundle.get("importance_semua") or {
    bundle["nama_model"]: bundle.get("importance", {})
}
MODEL_UTAMA = "Decision Tree" if "Decision Tree" in SEMUA_MODEL else bundle["nama_model"]
DAFTAR_MODEL = [MODEL_UTAMA] + [n for n in SEMUA_MODEL if n != MODEL_UTAMA]

# ---------- Definisi input ----------
YN = {"Tidak": 0, "Ya": 1}
GENDER = {"Laki-laki": 0, "Perempuan": 1}
ETNIS = {"Kaukasia": 0, "Afrika-Amerika": 1, "Asia": 2, "Lainnya": 3}
EDU = {"Tidak ada": 0, "SMA": 1, "Sarjana": 2, "Pascasarjana": 3}

# key: (label, min, max, default, step, keterangan)
NUM = {
    "Age": ("Usia (tahun)", 5, 80, 30, 1, "Rentang data: 5–80 tahun"),
    "BMI": ("Indeks Massa Tubuh (kg/m²)", 15.0, 40.0, 24.0, 0.1, "Normal: 18,5–24,9"),
    "PhysicalActivity": ("Aktivitas fisik (jam/minggu)", 0.0, 10.0, 3.0, 0.1, "Anjuran ≥ 2,5 jam/minggu"),
    "DietQuality": ("Kualitas diet (skor 0–10)", 0.0, 10.0, 5.0, 0.1, "Makin tinggi makin baik"),
    "SleepQuality": ("Kualitas tidur (skor 4–10)", 4.0, 10.0, 7.0, 0.1, "Makin tinggi makin baik"),
    "PollutionExposure": ("Paparan polusi (skor 0–10)", 0.0, 10.0, 4.0, 0.1, "Makin tinggi makin terpapar"),
    "PollenExposure": ("Paparan serbuk sari (skor 0–10)", 0.0, 10.0, 4.0, 0.1, "Makin tinggi makin terpapar"),
    "DustExposure": ("Paparan debu (skor 0–10)", 0.0, 10.0, 4.0, 0.1, "Makin tinggi makin terpapar"),
    "LungFunctionFEV1": ("FEV1 (liter)", 1.0, 4.0, 2.8, 0.01, "Volume hembus paksa 1 detik. Normal ± 2,5–4,0 L"),
    "LungFunctionFVC": (
        "FVC (liter)",
        1.5,
        6.0,
        3.6,
        0.01,
        "Kapasitas vital paksa. Normal ± 3,0–5,0 L; rasio FEV1/FVC normal ≥ 0,70",
    ),
}
OPSI = {
    "Gender": ("Jenis kelamin", GENDER),
    "Ethnicity": ("Etnis", ETNIS),
    "EducationLevel": ("Pendidikan terakhir", EDU),
}
BIN = {
    "Smoking": "Perokok",
    "FamilyHistoryAsthma": "Riwayat asma pada keluarga",
    "HistoryOfAllergies": "Riwayat alergi",
    "PetAllergy": "Alergi hewan peliharaan",
    "Eczema": "Eksim (dermatitis atopik)",
    "HayFever": "Hay fever (rinitis alergi)",
    "GastroesophagealReflux": "Refluks lambung (GERD)",
    "Wheezing": "Mengi (napas berbunyi)",
    "ShortnessOfBreath": "Sesak napas",
    "ChestTightness": "Dada terasa sesak",
    "Coughing": "Batuk berulang",
    "NighttimeSymptoms": "Gejala memburuk di malam hari",
    "ExerciseInduced": "Gejala muncul saat olahraga",
}

SARAN_KLINIS = {
    "tinggi": "Disarankan pemeriksaan lanjutan (spirometri/konsultasi dokter paru).",
    "sedang": "Pantau gejala dan pertimbangkan konsultasi dokter.",
    "rendah": "Pertahankan gaya hidup sehat; periksa bila gejala muncul.",
}

DEFAULT = {k: v[3] for k, v in NUM.items()}
DEFAULT.update({"Gender": "Laki-laki", "Ethnicity": "Kaukasia", "EducationLevel": "SMA"})
DEFAULT.update({k: "Tidak" for k in BIN})

CONTOH_TINGGI = {
    **DEFAULT,
    "Age": 35,
    "BMI": 31.0,
    "PhysicalActivity": 1.0,
    "SleepQuality": 5.0,
    "PollutionExposure": 8.5,
    "PollenExposure": 8.0,
    "DustExposure": 8.5,
    "LungFunctionFEV1": 1.8,
    "LungFunctionFVC": 3.2,
    **{
        k: "Ya"
        for k in [
            "Smoking",
            "FamilyHistoryAsthma",
            "HistoryOfAllergies",
            "PetAllergy",
            "Eczema",
            "HayFever",
            "Wheezing",
            "ShortnessOfBreath",
            "ChestTightness",
            "Coughing",
            "NighttimeSymptoms",
            "ExerciseInduced",
        ]
    },
}
CONTOH_RENDAH = {
    **DEFAULT,
    "Age": 28,
    "BMI": 22.0,
    "PhysicalActivity": 6.0,
    "DietQuality": 7.5,
    "SleepQuality": 8.5,
    "PollutionExposure": 1.5,
    "PollenExposure": 1.5,
    "DustExposure": 1.5,
    "LungFunctionFEV1": 3.5,
    "LungFunctionFVC": 4.2,
}

for k, v in DEFAULT.items():
    st.session_state.setdefault(k, v)


def isi_contoh(data: dict) -> None:
    for k, v in data.items():
        st.session_state[k] = v


# ---------- Gaya (light-mode) ----------
st.markdown(
    """
<style>
.stApp {background-color:#F7FAFC; color:#1A202C;}
.kartu {padding:1.2rem 1.5rem; border-radius:12px; border:1px solid; margin:0.5rem 0;}
.kartu h2 {margin:0 0 .3rem 0;}
.tinggi {background:#FDECEA; border-color:#E53E3E; color:#822727;}
.sedang {background:#FFF5E0; border-color:#DD8A1B; color:#7B4A06;}
.rendah {background:#E8F7EE; border-color:#2F9E5B; color:#1B5E36;}
</style>
""",
    unsafe_allow_html=True,
)

# ---------- Sidebar ----------
with st.sidebar:
    st.header("Demo Cepat")
    st.caption("Isi Contoh Data Pasien")
    st.button(
        "Contoh Pasien Risiko Tinggi",
        on_click=isi_contoh,
        args=(CONTOH_TINGGI,),
        use_container_width=True,
    )
    st.button(
        "Contoh Pasien Risiko Rendah",
        on_click=isi_contoh,
        args=(CONTOH_RENDAH,),
        use_container_width=True,
    )
    st.button("Reset Form", on_click=isi_contoh, args=(DEFAULT,), use_container_width=True)
    st.divider()
    st.subheader("Pilih Model ML")
    pilihan = st.selectbox(
        "Model yang dipakai untuk prediksi",
        DAFTAR_MODEL,
        index=DAFTAR_MODEL.index(MODEL_UTAMA),
        format_func=lambda n: f"{n} (utama)" if n == MODEL_UTAMA else n,
        key="pilih_model",
    )
    model = SEMUA_MODEL[pilihan]
    m = bundle.get("metrik", {}).get(pilihan)
    if m:
        st.caption(
            f"Data uji: Recall {m['Recall']:.2f} · ROC-AUC {m['ROC_AUC']:.2f} · F1 {m['F1_Test']:.2f}"
        )
    st.caption("Alat bantu skrining awal, **bukan** pengganti diagnosis dokter.")


def num(k: str) -> None:
    lbl, mn, mx, _, step, hlp = NUM[k]
    st.number_input(lbl, min_value=mn, max_value=mx, step=step, key=k, help=hlp)


def opsi(k: str) -> None:
    lbl, mp = OPSI[k]
    st.selectbox(lbl, list(mp), key=k)


def biner(k: str) -> None:
    st.radio(BIN[k], list(YN), key=k, horizontal=True)


# ---------- Form ----------
st.title("Deteksi Risiko Penyakit Asma")
st.write("Isi data pasien pada tiga tab di bawah, lalu klik **Prediksi Risiko**.")
st.info(
    "**Catatan keterbatasan:** model dilatih pada dataset sintetis Kaggle dengan sinyal prediktif "
    "sangat lemah (korelasi fitur–diagnosis maksimum 0,054). Keluaran model dapat tidak sejalan "
    "dengan logika klinis. Aplikasi ini mendemonstrasikan alur deployment machine learning, "
    "bukan alat diagnosis."
)

tab1, tab2, tab3 = st.tabs(["1. Profil & Gaya Hidup", "2. Riwayat Medis & Alergi", "3. Gejala Klinis"])
with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        for k in ["Gender", "Ethnicity", "EducationLevel"]:
            opsi(k)
        num("Age")
        num("BMI")
    with c2:
        biner("Smoking")
        for k in ["PhysicalActivity", "DietQuality", "SleepQuality"]:
            num(k)
    with c3:
        for k in PAPARAN:
            num(k)
with tab2:
    c1, c2 = st.columns(2)
    with c1:
        for k in ["FamilyHistoryAsthma", "HistoryOfAllergies", "PetAllergy"]:
            biner(k)
    with c2:
        for k in ["Eczema", "HayFever", "GastroesophagealReflux"]:
            biner(k)
with tab3:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Gejala**")
        for k in GEJALA:
            biner(k)
    with c2:
        st.markdown("**Fungsi paru (spirometri)**")
        num("LungFunctionFEV1")
        num("LungFunctionFVC")


# ---------- Prediksi ----------
def kumpulkan() -> pd.DataFrame:
    s = st.session_state
    row = {k: s[k] for k in NUM}
    row["Gender"] = GENDER[s["Gender"]]
    row["Ethnicity"] = ETNIS[s["Ethnicity"]]
    row["EducationLevel"] = EDU[s["EducationLevel"]]
    row.update({k: YN[s[k]] for k in BIN})
    return pd.DataFrame([row])[fitur_input]


def prediksi(df_mentah: pd.DataFrame) -> float:
    df_fe = tambah_fitur(df_mentah, bounds)
    return float(model.predict_proba(df_fe)[0][1])


def faktor_pemicu(r: pd.Series) -> list[str]:
    f = []
    gejala = [BIN[k] for k in GEJALA if r[k] == 1]
    if gejala:
        f.append("Gejala respiratorik: " + ", ".join(gejala).lower())
    rasio = r["LungFunctionFEV1"] / max(float(r["LungFunctionFVC"]), 1e-6)
    if rasio < 0.70:
        f.append(f"Rasio FEV1/FVC rendah ({rasio:.2f} < 0,70) – indikasi hambatan aliran napas")
    if r["Smoking"] == 1:
        f.append("Merokok")
    for k in [
        "FamilyHistoryAsthma",
        "HistoryOfAllergies",
        "PetAllergy",
        "Eczema",
        "HayFever",
        "GastroesophagealReflux",
    ]:
        if r[k] == 1:
            f.append(BIN[k])
    for k, n in [("PollutionExposure", "polusi"), ("PollenExposure", "serbuk sari"), ("DustExposure", "debu")]:
        if r[k] >= 7:
            f.append(f"Paparan {n} tinggi ({r[k]:.1f}/10)")
    if r["BMI"] >= 30:
        f.append(f"Obesitas (BMI {r['BMI']:.1f})")
    return f


def skor_klinis(r: pd.Series) -> tuple[int, str]:
    """Skor aturan ilustratif (BUKAN hasil model, bukan alat klinis tervalidasi). Maks 13 poin."""
    rasio = r["LungFunctionFEV1"] / max(float(r["LungFunctionFVC"]), 1e-6)
    poin = sum(int(r[k] == 1) for k in GEJALA)
    poin += 3 if rasio < 0.70 else 0
    poin += int(r["FamilyHistoryAsthma"] == 1)
    poin += int(any(r[k] == 1 for k in ["HistoryOfAllergies", "PetAllergy", "Eczema", "HayFever"]))
    poin += int(r["Smoking"] == 1)
    poin += int(np.mean([r[k] for k in PAPARAN]) >= 7)
    kat = "tinggi" if poin >= 8 else "sedang" if poin >= 4 else "rendah"
    return poin, kat


st.divider()
if st.button("Prediksi Risiko", type="primary"):
    data = kumpulkan()
    p = prediksi(data)
    r = data.iloc[0]
    rasio_fev = r["LungFunctionFEV1"] / max(float(r["LungFunctionFVC"]), 1e-6)

    if p >= 0.5:
        kelas, judul = "tinggi", "RISIKO TINGGI"
    elif p >= 0.25:
        kelas, judul = "sedang", "RISIKO SEDANG"
    else:
        kelas, judul = "rendah", "RISIKO RENDAH"

    poin_k, kat_k = skor_klinis(r)
    k1, k2 = st.columns([2, 1])
    with k1:
        st.markdown(
            f'<div class="kartu {kat_k}"><h2>PENILAIAN KLINIS: RISIKO {kat_k.upper()}</h2>'
            f"<b>Skor {poin_k} dari 13 poin</b> (berbasis aturan: gejala, rasio FEV1/FVC, riwayat "
            f"keluarga/alergi, merokok, paparan lingkungan)<br>{SARAN_KLINIS[kat_k]}</div>",
            unsafe_allow_html=True,
        )
        st.progress(poin_k / 13)
    with k2:
        st.metric("Skor gejala (0–6)", int(sum(r[k] for k in GEJALA)))
        st.metric("Rasio FEV1/FVC", f"{rasio_fev:.2f}", help="Normal ≥ 0,70")

    st.markdown(
        f'<div class="kartu {kelas}"><b>Prediksi model ML ({pilihan}, eksperimental): {judul}</b><br>'
        f"Probabilitas asma menurut model: <b>{p:.1%}</b></div>",
        unsafe_allow_html=True,
    )

    urut = {"rendah": 0, "sedang": 1, "tinggi": 2}
    if abs(urut[kat_k] - urut[kelas]) >= 2:
        st.warning(
            "Prediksi model ML BERTENTANGAN dengan penilaian klinis berbasis aturan. Utamakan penilaian "
            "klinis dan pemeriksaan dokter; ini menunjukkan keterbatasan model yang dilatih pada data "
            "sintetis dengan sinyal prediktif lemah."
        )

    st.subheader("Faktor pemicu utama dari input")
    pemicu = faktor_pemicu(r)
    if pemicu:
        for x in pemicu:
            st.markdown(f"- {x}")
    else:
        st.write("Tidak ada faktor risiko menonjol pada input.")

    with st.expander(f"Faktor terpenting menurut model {pilihan} (global)"):
        st.bar_chart(pd.Series(IMPORTANCE_SEMUA.get(pilihan, {})).sort_values())

    st.caption("Hasil ini adalah estimasi statistik dari data historis, bukan diagnosis medis.")
