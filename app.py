import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Klasifikasi Depresi Mahasiswa: RF vs XGBoost", page_icon="🧠", layout="wide")

BASE = Path(__file__).resolve().parent
NEEDED = ["model_meta.json", "Student_Depression_Dataset.csv"]
missing = [f for f in NEEDED if not (BASE / f).exists()]
if missing:
    st.error("File berikut tidak ditemukan di folder yang sama dengan app.py: " + ", ".join(missing))
    st.info("Letakkan semua file ini dalam SATU folder bersama app.py. File model (.joblib) dan model_meta.json "
            "dihasilkan dengan menjalankan notebook sampai bagian 7 (Simpan Model).")
    st.stop()

def build_models(data, params):
    """Latih ulang RF & XGBoost dengan preprocessing + hyperparameter yang sama seperti di notebook."""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder
    from xgboost import XGBClassifier
    y = (data["Depression"] == "Yes").astype(int)
    X = data.drop(columns="Depression")
    def make_pre():
        return ColumnTransformer([
            ("ord", OrdinalEncoder(categories=[["Critical", "Abnormal", "Normal", "Good"],
                                               ["Lower Middle class", "Middle class", "Rich class"]]),
             ["Health_condition", "Family_background"]),
            ("nom", OneHotEncoder(handle_unknown="ignore", drop="if_binary"),
             ["Gender", "Relationship_status", "Marital_status", "Living_style", "friend_circle", "Home_division"]),
            ("num", MinMaxScaler(), ["Age", "Current_semester", "CGPA", "Cost_without_study"])])
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    spw = (y_tr == 0).sum() / (y_tr == 1).sum()
    rf = Pipeline([("pre", make_pre()), ("clf", RandomForestClassifier(
        class_weight="balanced", random_state=42, n_jobs=-1, **params.get("Random Forest", {})))])
    xgb = Pipeline([("pre", make_pre()), ("clf", XGBClassifier(
        scale_pos_weight=spw, eval_metric="logloss", random_state=42, n_jobs=-1, **params.get("XGBoost", {})))])
    return {"Random Forest": rf.fit(X_tr, y_tr), "XGBoost": xgb.fit(X_tr, y_tr)}

@st.cache_resource(show_spinner="Menyiapkan model...")
def load_models():
    meta = json.load(open(BASE / "model_meta.json"))
    try:
        models = {"Random Forest": joblib.load(BASE / "model_random_forest.joblib"),
                  "XGBoost": joblib.load(BASE / "model_xgboost.joblib")}
        for m in models.values():          # uji cepat: pastikan model benar-benar bisa dipakai
            m.predict_proba(pd.read_csv(BASE / "Student_Depression_Dataset.csv").drop(columns="Depression").head(2))
    except Exception:
        # versi library di server berbeda dari saat model disimpan -> latih ulang dari CSV
        models = build_models(pd.read_csv(BASE / "Student_Depression_Dataset.csv"), meta["best_params"])
    return models, meta

@st.cache_data
def load_data():
    return pd.read_csv(BASE / "Student_Depression_Dataset.csv")

models, meta = load_models()
df = load_data()
COL = {"Tidak Depresi": "#2E7D32", "Depresi": "#C62828"}

st.title("🧠 Klasifikasi Depresi Mahasiswa")
st.caption("Perbandingan Random Forest dan XGBoost · UAS Analitik Data. "
           "Aplikasi ini untuk keperluan akademik dan **bukan alat diagnosis medis**.")

tab1, tab2, tab3 = st.tabs(["🔮 Prediksi", "📊 Eksplorasi Data", "⚖️ Perbandingan Model"])

with tab1:
    st.subheader("Input Profil Mahasiswa")
    c1, c2, c3 = st.columns(3)
    with c1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.slider("Usia", int(df.Age.min()), int(df.Age.max()), 22)
        semester = st.slider("Semester saat ini", 1, 13, 5)
        cgpa = st.slider("CGPA", 2.0, 4.0, 3.4, step=0.01)
    with c2:
        family = st.selectbox("Latar belakang keluarga", ["Lower Middle class", "Middle class", "Rich class"], index=1)
        rel = st.selectbox("Status hubungan", ["Single", "In a Relationship", "Complicated"])
        marital = st.selectbox("Status pernikahan", ["Unmarried", "Married", "Separated"])
        living = st.selectbox("Tempat tinggal", ["Bachelor", "Family"])
    with c3:
        friend = st.radio("Memiliki lingkar pertemanan", ["Yes", "No"], horizontal=True)
        health = st.selectbox("Kondisi kesehatan", ["Good", "Normal", "Abnormal", "Critical"], index=1)
        cost = st.number_input("Biaya hidup di luar kuliah", 0, 40000, 11000, step=500)
        division = st.selectbox("Divisi asal", sorted(df.Home_division.unique()))

    X_in = pd.DataFrame([{
        "Gender": gender, "Age": age, "Family_background": family, "Relationship_status": rel,
        "Marital_status": marital, "Living_style": living, "Current_semester": semester, "CGPA": cgpa,
        "friend_circle": friend, "Health_condition": health, "Cost_without_study": cost, "Home_division": division}])

    if st.button("Prediksi", type="primary"):
        cols = st.columns(2)
        probs = {}
        for col, (name, m) in zip(cols, models.items()):
            p = float(m.predict_proba(X_in)[0, 1]); probs[name] = p
            label = "Depresi" if p >= 0.5 else "Tidak Depresi"
            with col:
                st.markdown(f"#### {name}")
                st.markdown(f"<h3 style='color:{COL[label]};margin-top:0'>{label}</h3>", unsafe_allow_html=True)
                fig = go.Figure(go.Indicator(mode="gauge+number", value=p*100, number={"suffix": "%"},
                    title={"text": "Probabilitas Depresi"},
                    gauge={"axis": {"range": [0, 100]}, "bar": {"color": COL[label]},
                           "threshold": {"line": {"color": "black", "width": 3}, "value": 50}}))
                fig.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=10))
                st.plotly_chart(fig, width="stretch")
        if (probs["Random Forest"] >= .5) != (probs["XGBoost"] >= .5):
            st.warning("Kedua model memberi hasil berbeda untuk profil ini. Tinjau probabilitas masing-masing.")
        else:
            st.success("Kedua model memberi kesimpulan yang sama.")
        st.info("Hasil ini hanya prediksi statistik dari data survei. Jika Anda atau seseorang yang Anda kenal merasa "
                "tertekan, berbicaralah dengan konselor kampus atau tenaga profesional kesehatan jiwa.")

with tab2:
    st.subheader("Ringkasan Dataset")
    m1, m2, m3 = st.columns(3)
    m1.metric("Jumlah data", f"{len(df):,}")
    m2.metric("Jumlah fitur", df.shape[1] - 1)
    m3.metric("% Depresi", f"{(df.Depression == 'Yes').mean()*100:.1f}%")
    a, b = st.columns(2)
    dist = df.Depression.map({"Yes": "Depresi", "No": "Tidak Depresi"}).value_counts().reset_index()
    dist.columns = ["Kelas", "Jumlah"]
    a.plotly_chart(px.pie(dist, names="Kelas", values="Jumlah", color="Kelas", color_discrete_map=COL,
                          title="Distribusi Kelas"), width="stretch")
    fitur = st.selectbox("Persentase depresi menurut", ["Health_condition", "Relationship_status", "Marital_status",
                         "Family_background", "Living_style", "friend_circle", "Gender", "Home_division"])
    g = (df.groupby(fitur).Depression.apply(lambda s: (s == "Yes").mean()*100).reset_index(name="Persen Depresi")
           .sort_values("Persen Depresi"))
    b.plotly_chart(px.bar(g, x="Persen Depresi", y=fitur, orientation="h", title=f"% Depresi per {fitur}",
                          color_discrete_sequence=["#C62828"]), width="stretch")
    with st.expander("Lihat data"):
        st.dataframe(df, width="stretch", height=300)

with tab3:
    st.subheader("Hasil Evaluasi pada Data Uji (20%)")
    mt = pd.DataFrame(meta["metrics"])
    st.dataframe(mt, width="stretch", hide_index=True)
    mm = mt.melt(id_vars=["Model", "Tahap"], var_name="Metrik", value_name="Nilai")
    mm["Kombinasi"] = mm.Model + " - " + mm.Tahap
    fig = px.bar(mm, x="Metrik", y="Nilai", color="Kombinasi", barmode="group", range_y=[0.9, 1.0])
    st.plotly_chart(fig, width="stretch")
    st.markdown(f"**Model terbaik (F1 lalu ROC-AUC):** `{meta['best_model']}`")
    st.markdown("**Validasi silang 5-fold (model tuned)**")
    st.dataframe(pd.DataFrame(meta["cv"]), width="stretch", hide_index=True)
    c1, c2 = st.columns(2)
    for col, (n, d) in zip((c1, c2), meta["feature_importance"].items()):
        s = pd.Series(d).sort_values().reset_index(); s.columns = ["Fitur", "Importance"]
        col.plotly_chart(px.bar(s, x="Importance", y="Fitur", orientation="h", title=f"Top 10 Fitur - {n}"),
                         width="stretch")
    with st.expander("Hyperparameter terbaik"):
        st.json(meta["best_params"])
st.caption("Dataset: Student Depression Dataset. Data survei, bukan diagnosis klinis.")
