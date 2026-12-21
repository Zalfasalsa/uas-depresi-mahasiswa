"""
Klasifikasi Depresi Mahasiswa - Random Forest vs XGBoost
Tampilan baru. Membutuhkan file berikut di folder yang sama:
  - model_random_forest.joblib
  - model_xgboost.joblib
  - model_meta.json
  - Student_Depression_Dataset.csv   (opsional, untuk tab Eksplorasi Data)
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder
from xgboost import XGBClassifier

st.set_page_config(page_title="Klasifikasi Depresi Mahasiswa", page_icon="🧠", layout="wide")

BASE = Path(__file__).parent
RS = 42

# ---- Palet ---------------------------------------------------------------
INK, MUTED, LINE = "#1C2333", "#66708A", "#DDE2EC"
INDIGO, TEAL, ROSE = "#4455C9", "#1F8A7A", "#C93A5E"
TEAL_TINT, ROSE_TINT = "#E3F3F0", "#FBE7ED"

ORD_COLS = ["Health_condition", "Family_background"]
NOM_COLS = ["Gender", "Relationship_status", "Marital_status", "Living_style", "friend_circle", "Home_division"]

LABEL = {
    "Gender": "Gender", "Family_background": "Latar belakang keluarga",
    "Relationship_status": "Status hubungan", "Marital_status": "Status pernikahan",
    "Living_style": "Tempat tinggal", "friend_circle": "Lingkar pertemanan",
    "Health_condition": "Kondisi kesehatan", "Home_division": "Divisi asal",
    "Age": "Usia", "Current_semester": "Semester", "CGPA": "CGPA",
    "Cost_without_study": "Biaya hidup di luar kuliah",
}

# ---- Gaya ----------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,800&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');
:root{--ink:#1C2333;--muted:#66708A;--line:#DDE2EC;--indigo:#4455C9;--teal:#1F8A7A;--rose:#C93A5E;}
.stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp li, .stApp td, .stApp th,
.stApp [data-testid="stMarkdownContainer"]{font-family:'Plus Jakarta Sans',system-ui,sans-serif;}
.stApp h1,.stApp h2,.stApp h3,.hd,.big{font-family:'Bricolage Grotesque','Plus Jakarta Sans',sans-serif !important;}
header[data-testid="stHeader"]{background:transparent;}
.block-container{max-width:1180px;padding-top:2.4rem;padding-bottom:4rem;}

/* judul */
.hero{margin:0 0 1.4rem 0;}
.hero .hd{font-size:2.5rem;font-weight:800;letter-spacing:-.02em;line-height:1.1;color:var(--ink);margin:0;}
.hero p{color:var(--muted);margin:.5rem 0 0 0;max-width:62ch;line-height:1.55;}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin-top:1rem;}
.chip{background:#fff;border:1px solid var(--line);border-radius:999px;padding:5px 13px;font-size:.82rem;color:var(--ink);}
.chip b{font-weight:700;}

/* tab */
.stTabs [data-baseweb="tab-list"]{gap:4px;border-bottom:1px solid var(--line);}
.stTabs [data-baseweb="tab"]{height:46px;padding:0 18px;font-weight:600;color:var(--muted);}
.stTabs [aria-selected="true"]{color:var(--indigo);}
.stTabs [data-baseweb="tab-highlight"]{background:var(--indigo);height:3px;}

/* kartu input */
[class*="st-key-card_"]{background:#fff;border:1px solid var(--line) !important;border-radius:16px !important;padding:.4rem .6rem .8rem .6rem;}
.sec{display:flex;align-items:baseline;gap:10px;margin:.5rem 0 .8rem 0;}
.sec b{font-family:'Bricolage Grotesque',sans-serif;font-size:1.15rem;color:var(--ink);}
.sec span{color:var(--muted);font-size:.85rem;}
[data-baseweb="select"] > div, [data-baseweb="input"]{border-radius:10px !important;}

/* panel hasil */
div[data-testid="stColumn"]:has(.res){position:sticky;top:1rem;align-self:flex-start;}
.res{background:#fff;border:1px solid var(--line);border-radius:20px;overflow:hidden;}
.res-top{padding:22px 22px 14px 22px;text-align:center;}
.res-top .verdict{font-family:'Bricolage Grotesque',sans-serif;font-weight:800;font-size:1.35rem;line-height:1.2;margin-top:2px;}
.res-top .sub{font-size:.85rem;color:var(--muted);margin-top:4px;}
.res-body{padding:16px 22px 20px 22px;border-top:1px solid var(--line);}
.mrow{display:grid;grid-template-columns:1fr 52px;gap:4px 10px;align-items:center;margin-bottom:14px;}
.mname{font-weight:600;font-size:.92rem;}
.mname em{font-style:normal;font-weight:500;font-size:.72rem;color:var(--indigo);background:#E9ECFA;border-radius:6px;padding:2px 7px;margin-left:6px;}
.mval{text-align:right;font-weight:700;font-variant-numeric:tabular-nums;}
.mbar{grid-column:1 / span 2;height:8px;background:#E6EAF2;border-radius:99px;overflow:hidden;}
.mbar i{display:block;height:100%;border-radius:99px;}
.note{font-size:.82rem;color:var(--muted);line-height:1.5;}
.help{margin-top:12px;background:#FBE7ED;color:#6E1B33;border-radius:12px;padding:12px 14px;font-size:.85rem;line-height:1.5;}

/* kartu statistik */
.stat{background:#fff;border:1px solid var(--line);border-radius:14px;padding:16px 18px;height:100%;}
.stat .l{color:var(--muted);font-size:.82rem;}
.stat .big{font-size:1.9rem;font-weight:800;letter-spacing:-.02em;color:var(--ink);margin-top:2px;}
.stat .s{color:var(--muted);font-size:.78rem;margin-top:2px;}
.best{background:var(--ink);color:#fff;border-radius:16px;padding:20px 24px;display:flex;flex-wrap:wrap;gap:12px 36px;align-items:center;margin-bottom:1rem;}
.best .hd{font-size:1.5rem;font-weight:800;}
.best small{color:#AEB7CC;display:block;font-size:.8rem;}
.best .m{font-family:'Bricolage Grotesque',sans-serif;font-size:1.5rem;font-weight:800;}
.foot{color:var(--muted);font-size:.8rem;margin-top:2.5rem;border-top:1px solid var(--line);padding-top:1rem;}
h3{margin-top:1.6rem !important;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def H(s: str):
    """Render HTML tanpa indentasi/baris kosong (agar tidak dibaca sebagai blok kode markdown)."""
    st.markdown("\n".join(l.strip() for l in s.strip().splitlines() if l.strip()), unsafe_allow_html=True)


def pct(x, d=0):
    return f"{x * 100:.{d}f}%"


def pretty_feat(name: str) -> str:
    for k in sorted(LABEL, key=len, reverse=True):
        if name.startswith(k):
            rest = name[len(k):].lstrip("_")
            return f"{LABEL[k]}: {rest}" if rest else LABEL[k]
    return name


# ---- Muat model, metadata, data -----------------------------------------
NUM_COLS = ["Age", "Current_semester", "CGPA", "Cost_without_study"]
ORD_ORDER = [["Critical", "Abnormal", "Normal", "Good"], ["Lower Middle class", "Middle class", "Rich class"]]


def retrain(name, df, params):
    """Latih ulang model dengan pipeline dan split yang sama seperti notebook."""
    pre = ColumnTransformer([
        ("ord", OrdinalEncoder(categories=ORD_ORDER), ORD_COLS),
        ("nom", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), NOM_COLS),
        ("num", MinMaxScaler(), NUM_COLS)])
    y = (df["Depression"] == "Yes").astype(int)
    X = df.drop(columns="Depression")
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)
    if name == "Random Forest":
        clf = RandomForestClassifier(class_weight="balanced", random_state=RS, n_jobs=-1, **params)
    else:
        spw = (ytr == 0).sum() / (ytr == 1).sum()
        clf = XGBClassifier(scale_pos_weight=spw, eval_metric="logloss", random_state=RS, n_jobs=-1, **params)
    return Pipeline([("pre", pre), ("clf", clf)]).fit(Xtr, ytr)


@st.cache_resource(show_spinner="Memuat model...")
def load_models():
    out, retrained = {}, False
    for name, f in [("Random Forest", "model_random_forest.joblib"), ("XGBoost", "model_xgboost.joblib")]:
        p = BASE / f
        try:
            out[name] = joblib.load(p)
        except Exception:  # versi scikit-learn/xgboost berbeda atau file hilang
            df = load_data()
            if df is None:
                continue
            out[name] = retrain(name, df, load_meta().get("best_params", {}).get(name, {}))
            retrained = True
    return out, retrained


@st.cache_data
def load_meta():
    p = BASE / "model_meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


@st.cache_data(show_spinner="Memuat dataset...")
def load_data():
    for cand in ["Student_Depression_Dataset.csv", "data/Student_Depression_Dataset.csv"]:
        p = BASE / cand
        if p.exists():
            return pd.read_csv(p).drop_duplicates().dropna().reset_index(drop=True)
    return None


@st.cache_data(show_spinner="Menghitung kurva evaluasi...")
def eval_curves(_models, df):
    y = (df["Depression"] == "Yes").astype(int)
    X = df.drop(columns="Depression")
    _, Xte, _, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RS)
    out = {}
    for n, m in _models.items():
        pr = m.predict_proba(Xte)[:, 1]
        fpr, tpr, _ = roc_curve(yte, pr)
        out[n] = {"fpr": fpr, "tpr": tpr, "auc": auc(fpr, tpr), "cm": confusion_matrix(yte, (pr >= 0.5).astype(int))}
    return out


def style_fig(fig, h=360):
    fig.update_layout(
        height=h, margin=dict(l=10, r=10, t=44, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Plus Jakarta Sans, sans-serif", color=INK), title_font=dict(size=15),
        legend=dict(orientation="h", y=-0.18),
    )
    fig.update_xaxes(gridcolor="#E6EAF2", zeroline=False)
    fig.update_yaxes(gridcolor="#E6EAF2", zeroline=False)
    return fig


(models, retrained), meta, data = load_models(), load_meta(), load_data()

if not models:
    st.error("Model tidak bisa dimuat. Pastikan file .joblib cocok dengan versi library, atau sertakan "
             "Student_Depression_Dataset.csv dan model_meta.json agar model bisa dilatih ulang.")
    st.stop()

best = meta.get("best_model", next(iter(models)))
if best not in models:
    best = next(iter(models))
metrics = pd.DataFrame(meta.get("metrics", []))

# ---- Judul ---------------------------------------------------------------
chips = [f"<span class='chip'><b>{len(models)}</b> model dibandingkan</span>"]
if data is not None:
    chips.insert(0, f"<span class='chip'><b>{len(data):,}</b> mahasiswa dalam dataset</span>".replace(",", "."))
if not metrics.empty:
    r = metrics[(metrics.Model == best) & (metrics.Tahap == "Tuned")]
    if not r.empty:
        chips.append(f"<span class='chip'>Model terbaik: <b>{best}</b> (F1 {r.iloc[0]['F1-Score']:.3f})</span>")
H(f"""
<div class="hero">
<div class="hd">🧠 Klasifikasi Depresi Mahasiswa</div>
<p>Masukkan profil mahasiswa, lalu lihat bagaimana Random Forest dan XGBoost menilainya.
Aplikasi ini dibuat untuk keperluan akademik dan <b>bukan alat diagnosis medis</b>.</p>
<div class="chips">{''.join(chips)}</div>
</div>
""")

if retrained:
    st.caption("Model dilatih ulang otomatis dari dataset karena file .joblib tidak cocok dengan versi library di server.")

tab_pred, tab_eda, tab_cmp = st.tabs(["Prediksi", "Eksplorasi Data", "Perbandingan Model"])

# =========================================================================
# TAB 1 - PREDIKSI
# =========================================================================
with tab_pred:
    pre = next(iter(models.values())).named_steps["pre"]
    ord_cats = {c: [str(v) for v in cats] for c, cats in zip(ORD_COLS, pre.named_transformers_["ord"].categories_)}
    nom_cats = {c: [str(v) for v in cats] for c, cats in zip(NOM_COLS, pre.named_transformers_["nom"].categories_)}

    def pick(options, wanted):
        return options.index(wanted) if wanted in options else 0

    def rng(col, lo, hi):
        if data is not None and col in data:
            return int(np.floor(data[col].min())), int(np.ceil(data[col].max()))
        return lo, hi

    a_lo, a_hi = rng("Age", 15, 40)
    s_lo, s_hi = rng("Current_semester", 1, 12)
    cg_hi = max(4.0, float(np.ceil(data["CGPA"].max()))) if data is not None else 4.0

    def sec(title, sub):
        H(f'<div class="sec"><b>{title}</b><span>{sub}</span></div>')

    left, right = st.columns([1.5, 1], gap="large")

    with left:
        with st.container(border=True, key="card_akademik"):
            sec("Akademik", "Kondisi perkuliahan saat ini")
            c1, c2 = st.columns(2)
            age = c1.slider("Usia", a_lo, a_hi, min(max(22, a_lo), a_hi))
            sem = c2.slider("Semester saat ini", s_lo, s_hi, min(max(5, s_lo), s_hi))
            cgpa = c1.slider("CGPA", 0.0, cg_hi, 3.40, 0.01)
            cost = c2.number_input("Biaya hidup di luar kuliah", min_value=0, value=11000, step=500)

        with st.container(border=True, key="card_latar"):
            sec("Latar belakang", "Asal dan tempat tinggal")
            c1, c2 = st.columns(2)
            gender = c1.selectbox("Gender", nom_cats["Gender"], index=pick(nom_cats["Gender"], "Female"))
            fam = c2.selectbox("Latar belakang keluarga", ord_cats["Family_background"],
                               index=pick(ord_cats["Family_background"], "Middle class"))
            living = c1.selectbox("Tempat tinggal", nom_cats["Living_style"],
                                  index=pick(nom_cats["Living_style"], "Bachelor"))
            division = c2.selectbox("Divisi asal", nom_cats["Home_division"],
                                    index=pick(nom_cats["Home_division"], "Barisal"))

        with st.container(border=True, key="card_sosial"):
            sec("Sosial dan kesehatan", "Hubungan, pernikahan, dan kondisi fisik")
            c1, c2 = st.columns(2)
            rel = c1.selectbox("Status hubungan", nom_cats["Relationship_status"],
                               index=pick(nom_cats["Relationship_status"], "Single"))
            mar = c2.selectbox("Status pernikahan", nom_cats["Marital_status"],
                               index=pick(nom_cats["Marital_status"], "Unmarried"))
            health = c1.selectbox("Kondisi kesehatan", ord_cats["Health_condition"],
                                  index=pick(ord_cats["Health_condition"], "Normal"))
            friends = c2.radio("Memiliki lingkar pertemanan", nom_cats["friend_circle"],
                               index=pick(nom_cats["friend_circle"], "Yes"), horizontal=True)

    row = pd.DataFrame([{
        "Gender": gender, "Family_background": fam, "Relationship_status": rel, "Marital_status": mar,
        "Living_style": living, "friend_circle": friends, "Health_condition": health,
        "Home_division": division, "Age": age, "Current_semester": sem, "CGPA": cgpa, "Cost_without_study": cost,
    }])
    probs = {n: float(m.predict_proba(row)[0, 1]) for n, m in models.items()}
    p_main = probs[best]
    risky = p_main >= 0.5
    color, tint = (ROSE, ROSE_TINT) if risky else (TEAL, TEAL_TINT)
    L = 282.74
    gauge = f"""
<svg viewBox="0 0 220 132" width="100%" style="max-width:300px">
<path d="M20 110 A90 90 0 0 1 200 110" fill="none" stroke="#fff" stroke-opacity=".75" stroke-width="16" stroke-linecap="round"/>
<path d="M20 110 A90 90 0 0 1 200 110" fill="none" stroke="{color}" stroke-width="16" stroke-linecap="round" stroke-dasharray="{p_main * L:.1f} {L}"/>
<line x1="110" y1="12" x2="110" y2="32" stroke="{INK}" stroke-width="2"/>
<text x="110" y="9" text-anchor="middle" font-size="8" fill="{INK}">ambang 50%</text>
<text x="110" y="98" text-anchor="middle" font-size="36" font-weight="800" fill="{INK}" style="font-family:'Bricolage Grotesque',sans-serif">{pct(p_main)}</text>
<text x="110" y="120" text-anchor="middle" font-size="9" fill="{MUTED}">skor kemungkinan berisiko</text>
</svg>"""
    verdict = "Profil ini terindikasi berisiko depresi" if risky else "Profil ini tidak terindikasi berisiko"

    rows = ""
    for n, p in sorted(probs.items(), key=lambda kv: kv[0] != best):
        c = ROSE if p >= 0.5 else TEAL
        tag = "<em>model utama</em>" if n == best else ""
        rows += (f'<div class="mrow"><div class="mname">{n}{tag}</div><div class="mval">{pct(p)}</div>'
                 f'<div class="mbar"><i style="width:{p * 100:.1f}%;background:{c}"></i></div></div>')

    agree = len({p >= 0.5 for p in probs.values()}) == 1
    agree_txt = ("Kedua model memberi hasil yang sama." if agree
                 else "Kedua model memberi hasil berbeda. Perlakukan hasil ini dengan lebih hati-hati.")
    help_box = ""
    if risky:
        help_box = ('<div class="help">Jika kamu atau orang di sekitarmu sedang merasa tertekan, bicarakan dengan '
                    'konselor kampus atau tenaga kesehatan jiwa. Layanan 119 ext. 8 (Kemenkes) tersedia untuk konsultasi.</div>')

    with right:
        H(f"""
<div class="res">
<div class="res-top" style="background:{tint}">
{gauge}
<div class="verdict" style="color:{color}">{verdict}</div>
<div class="sub">Berdasarkan {best}</div>
</div>
<div class="res-body">
{rows}
<div class="note">{agree_txt} Skor ini adalah perkiraan statistik dari data latih, bukan penilaian klinis.</div>
{help_box}
</div>
</div>
""")

# =========================================================================
# TAB 2 - EKSPLORASI DATA
# =========================================================================
with tab_eda:
    df = data
    if df is None:
        up = st.file_uploader("Dataset tidak ditemukan di folder aplikasi. Unggah Student_Depression_Dataset.csv", type="csv")
        if up is not None:
            df = pd.read_csv(up).drop_duplicates().dropna().reset_index(drop=True)
    if df is None:
        st.info("Unggah dataset untuk melihat eksplorasi data.")
    else:
        rate = (df["Depression"] == "Yes").mean()
        k = st.columns(4)
        for col, (l, v, s) in zip(k, [
            ("Jumlah data", f"{len(df):,}".replace(",", "."), "setelah dibersihkan"),
            ("Mahasiswa depresi", pct(rate, 1), f"{int((df['Depression'] == 'Yes').sum()):,} orang".replace(",", ".")),
            ("Rata-rata CGPA", f"{df['CGPA'].mean():.2f}", "skala 0-4"),
            ("Rata-rata usia", f"{df['Age'].mean():.1f}", "tahun"),
        ]):
            col.markdown(f'<div class="stat"><div class="l">{l}</div><div class="big">{v}</div><div class="s">{s}</div></div>',
                         unsafe_allow_html=True)

        cmap = {"No": TEAL, "Yes": ROSE}
        c1, c2 = st.columns([1, 1.5], gap="large")
        with c1:
            cnt = df["Depression"].value_counts().reset_index()
            cnt.columns = ["Depression", "n"]
            fig = px.pie(cnt, names="Depression", values="n", hole=0.62, color="Depression",
                         color_discrete_map=cmap, title="Distribusi kelas")
            fig.update_traces(textinfo="percent", textfont_size=14)
            st.plotly_chart(style_fig(fig, 380))
        with c2:
            cat = st.selectbox("Persentase depresi menurut", NOM_COLS + ORD_COLS, format_func=LABEL.get)
            g = (pd.crosstab(df[cat], df["Depression"], normalize="index")["Yes"] * 100).sort_values().reset_index()
            g.columns = [cat, "Persen"]
            fig = px.bar(g, x="Persen", y=cat, orientation="h", text=g["Persen"].map(lambda v: f"{v:.1f}%"),
                         title=f"% depresi per {LABEL[cat].lower()}")
            fig.update_traces(marker_color=INDIGO, textposition="outside", cliponaxis=False)
            fig.update_yaxes(title="")
            fig.update_xaxes(title="%", range=[0, max(100, g["Persen"].max() * 1.1)])
            st.plotly_chart(style_fig(fig, 380))

        c3, c4 = st.columns(2, gap="large")
        with c3:
            num = st.selectbox("Sebaran fitur numerik", ["Age", "Current_semester", "CGPA", "Cost_without_study"],
                               format_func=LABEL.get)
            fig = px.box(df, x="Depression", y=num, color="Depression", color_discrete_map=cmap,
                         title=f"{LABEL[num]} menurut kelas")
            fig.update_layout(showlegend=False)
            st.plotly_chart(style_fig(fig, 380))
        with c4:
            st.markdown("<div style='height:3.1rem'></div>", unsafe_allow_html=True)
            corr = df.select_dtypes("number").corr()
            corr.index = [LABEL.get(i, i) for i in corr.index]
            corr.columns = [LABEL.get(i, i) for i in corr.columns]
            fig = px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, aspect="auto",
                            color_continuous_scale=[[0, TEAL], [0.5, "#F3F5F9"], [1, ROSE]],
                            title="Korelasi fitur numerik")
            st.plotly_chart(style_fig(fig, 380))

# =========================================================================
# TAB 3 - PERBANDINGAN MODEL
# =========================================================================
with tab_cmp:
    if metrics.empty:
        st.info("model_meta.json tidak ditemukan, sehingga metrik tidak dapat ditampilkan.")
    else:
        t = metrics[(metrics.Model == best) & (metrics.Tahap == "Tuned")]
        if not t.empty:
            t = t.iloc[0]
            H(f"""
<div class="best">
<div><small>Model terbaik (F1, lalu ROC-AUC)</small><div class="hd">{best}</div></div>
<div><small>Akurasi</small><div class="m">{t['Akurasi']:.4f}</div></div>
<div><small>F1-Score</small><div class="m">{t['F1-Score']:.4f}</div></div>
<div><small>ROC-AUC</small><div class="m">{t['ROC-AUC']:.4f}</div></div>
</div>
""")

        st.markdown("### Metrik pada data uji")
        mcols = ["Akurasi", "Precision", "Recall", "F1-Score", "ROC-AUC"]
        st.dataframe(
            metrics, hide_index=True,
            column_config={c: st.column_config.ProgressColumn(c, min_value=0.0, max_value=1.0, format="%.4f") for c in mcols},
        )
        mm = metrics.melt(id_vars=["Model", "Tahap"], var_name="Metrik", value_name="Nilai")
        mm["Kombinasi"] = mm["Model"] + " - " + mm["Tahap"]
        ymin = max(0.0, np.floor((mm["Nilai"].min() - 0.02) * 100) / 100)
        fig = px.bar(mm, x="Metrik", y="Nilai", color="Kombinasi", barmode="group",
                     color_discrete_sequence=["#AEB7E8", INDIGO, "#9FD3CB", TEAL])
        fig.update_yaxes(range=[ymin, 1.005])
        st.plotly_chart(style_fig(fig, 380))

        if data is not None:
            st.markdown("### Kurva ROC dan confusion matrix")
            try:
                ev = eval_curves(models, data)
                c1, c2 = st.columns([1.2, 1], gap="large")
                with c1:
                    fig = go.Figure()
                    for (n, e), col in zip(ev.items(), [INDIGO, ROSE]):
                        fig.add_trace(go.Scatter(x=e["fpr"], y=e["tpr"], mode="lines", name=f"{n} (AUC {e['auc']:.4f})",
                                                 line=dict(color=col, width=3)))
                    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Acak",
                                             line=dict(color=MUTED, dash="dash")))
                    fig.update_xaxes(title="False positive rate")
                    fig.update_yaxes(title="True positive rate")
                    st.plotly_chart(style_fig(fig, 400))
                with c2:
                    pick_cm = st.radio("Confusion matrix", list(ev), horizontal=True)
                    fig = px.imshow(ev[pick_cm]["cm"], text_auto="d", color_continuous_scale=["#EEF0FB", INDIGO],
                                    x=["Tidak depresi", "Depresi"], y=["Tidak depresi", "Depresi"],
                                    labels=dict(x="Prediksi", y="Aktual"))
                    fig.update_coloraxes(showscale=False)
                    st.plotly_chart(style_fig(fig, 360))
            except Exception as e:  # noqa: BLE001
                st.warning(f"Kurva evaluasi tidak dapat dihitung: {e}")

        cv = pd.DataFrame(meta.get("cv", []))
        if not cv.empty:
            st.markdown("### Validasi silang 5-fold")
            cfg = {c: st.column_config.NumberColumn(c, format="%.4f") for c in cv.columns if c != "Model"}
            st.dataframe(cv, hide_index=True, column_config=cfg)

        fi = meta.get("feature_importance", {})
        if fi:
            st.markdown("### Fitur paling berpengaruh")
            cols = st.columns(len(fi), gap="large")
            for col, (n, d) in zip(cols, fi.items()):
                s = pd.Series(d).sort_values().tail(8)
                fig = px.bar(x=s.values, y=[pretty_feat(i) for i in s.index], orientation="h", title=n)
                fig.update_traces(marker_color=INDIGO if n == best else "#AEB7E8")
                fig.update_xaxes(title="Pentingnya fitur")
                fig.update_yaxes(title="")
                col.plotly_chart(style_fig(fig, 380))

        with st.expander("Waktu pelatihan dan parameter terbaik"):
            tt = meta.get("train_time", {})
            if tt:
                st.dataframe(pd.DataFrame({"Tahap": list(tt), "Waktu (detik)": list(tt.values())}), hide_index=True)
            st.json(meta.get("best_params", {}))

H("""<div class="foot">UAS Analitik Data · Aplikasi ini hanya untuk keperluan akademik dan tidak menggantikan
penilaian psikolog atau dokter.</div>""")
