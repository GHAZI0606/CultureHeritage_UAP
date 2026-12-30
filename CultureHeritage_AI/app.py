"""CultureHeritage AI — original museum-inspired Streamlit application."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from src.data import ARTIFACTS, SOURCE, FEATURES, NUMERIC, MEASURES, INDONESIAN, CLASSES
from src.inference import read_metrics, load_bundle, predict

st.set_page_config(page_title="CultureHeritage AI", page_icon="🏛️", layout="wide",
                   initial_sidebar_state="expanded")
st.markdown("""<style>
.block-container {max-width: 1280px; padding-top: 2.2rem;}
[data-testid="stSidebar"] {border-right: 1px solid #DED8CC;}
[data-testid="stMetric"] {background: #fffdf8; border: 1px solid #DED8CC; border-radius: 12px; padding: 18px;}
[data-testid="stMetricLabel"] {color: #645E53;}
h1, h2, h3 {letter-spacing:-.035em;}
.hero {background:#242C29;color:#F8F1DD;border-radius:18px;padding:40px 36px;margin-bottom:20px;border-left:7px solid #B88555;}
.hero h1 {color:#F8F1DD;font-family:Georgia,serif;font-size:clamp(2.2rem,5vw,3.8rem);line-height:1.03;margin:14px 0 18px;}
.hero p {color:#DDD7C6;max-width:700px;font-size:1.04rem;line-height:1.65;}
.eyebrow {font-size:.76rem;letter-spacing:.15em;text-transform:uppercase;color:#D9AF83;font-weight:700;}
.museum-mark {color:#9B603B;font-family:Georgia,serif;font-size:1.55rem;font-weight:700;}
.small-note {color:#6B6257;font-size:.9rem;}
</style>""", unsafe_allow_html=True)

@st.cache_data
def metrics():
    return read_metrics()

@st.cache_resource
def cached_model(name):
    return load_bundle(name)[1:]

@st.cache_data
def examples():
    return pd.read_csv(ARTIFACTS/"holdout_examples.csv")

def fmt(x): return f"{int(x):,}".replace(",", ".")

def title(main, sub=None):
    st.title(main)
    if sub: st.caption(sub)

def class_label(c):
    return f"{INDONESIAN.get(c,c)} · {c}"

def comparison(m):
    df = pd.DataFrame(m["results"]).T
    return df.rename(columns={"accuracy":"Accuracy", "precision_macro":"Precision macro",
        "recall_macro":"Recall macro", "f1_macro":"F1 macro", "f1_weighted":"F1 weighted",
        "roc_auc_macro_ovr":"ROC-AUC macro"})

def show_scores(m):
    st.dataframe(comparison(m).style.format("{:.2%}"), width="stretch")
    st.bar_chart(comparison(m)[["Accuracy","F1 macro"]], horizontal=True)
    st.caption("Semua model diuji pada test set yang sama. Macro memberi bobot setara untuk tiap kelas.")

def home(m):
    st.markdown("""<div class="hero"><span class="eyebrow">Museum collection · Machine learning</span>
    <h1>CultureHeritage AI</h1><p>Kenali jenis karya seni berdasarkan bahan, masa pembuatan, dan karakteristik fisiknya.
    Jelajahi data Museum of Modern Art dan bandingkan dua model klasifikasi.</p></div>""",unsafe_allow_html=True)
    a,b,c,d = st.columns(4)
    a.metric("Koleksi asli",fmt(m["audit"]["rows_raw"]))
    b.metric("Data bersih",fmt(m["audit"]["rows_clean"]))
    c.metric("Kategori",len(m["classes"]))
    d.metric("Model terpilih",m["best_model"])
    st.subheader("Jelajahi koleksi")
    st.caption("Delapan kelas dipilih dari klasifikasi katalog MoMA, bukan dari label buatan.")
    cards = st.columns(4)
    for i, key in enumerate(m["classes"]):
        with cards[i%4]:
            with st.container(border=True):
                st.markdown("**"+INDONESIAN[key]+"**")
                st.caption(key)
                st.write(fmt(m["audit"]["clean_classes"][key])+" karya")
    st.subheader("Bagaimana AI bekerja?")
    st.write("Metadata karya → pembersihan & transformasi fitur → Random Forest / XGBoost → kategori prediksi.")
    st.markdown(f"[Sumber dataset Kaggle]({SOURCE})")

def dataset(m):
    title("Eksplorasi dataset","Museum of Modern Art Collection · metadata tabular")
    a=m["audit"]
    x,y,z=st.columns(3)
    x.metric("Baris asli",fmt(a["rows_raw"])); y.metric("Kolom sumber",a["columns_raw"]); z.metric("Fitur model",a["feature_count"])
    st.subheader("Distribusi kategori yang digunakan")
    counts=pd.Series(a["clean_classes"],name="Jumlah").sort_values(ascending=False)
    st.bar_chart(counts,horizontal=True)
    left,right=st.columns(2)
    with left:
        st.subheader("Proses pembersihan")
        stages=pd.Series({"Data mentah":a["rows_raw"],"Delapan kategori":a["rows_selected"],
            "Metadata berguna":a["rows_useful"],"Unik per label":a["rows_unique_label"],"Data bersih":a["rows_clean"]})
        st.bar_chart(stages,horizontal=True)
        st.caption(f'{a["ambiguous_removed"]} baris dengan input sama namun label berbeda dibuang.')
    with right:
        st.subheader("Nilai kosong (data mentah)")
        missing=pd.Series(a["raw_missing_percent"],name="Persen").sort_values(ascending=False).head(12)
        st.bar_chart(missing,horizontal=True)
    st.subheader("Pembagian data")
    st.dataframe(pd.DataFrame({"Bagian":list(m["split"]),"Jumlah":list(m["split"].values())}),hide_index=True,width="stretch")
    st.caption("Stratified 80/10/10. Data berulang dengan fitur yang sama tidak disebar ke split berbeda.")
    with st.expander("Kolom yang digunakan dan alasan"):
        st.write(FEATURES)
        st.write("Title, Artist, Department, Classification, URL, ID dan data akuisisi tidak digunakan sebagai input. Kategori adalah target. Medium dapat berkaitan erat dengan kategori; ini adalah tugas klasifikasi metadata, bukan autentikasi karya.")

def model_page(m):
    title("Perbandingan model","Dua metode pembelajaran mesin untuk klasifikasi multi-kelas.")
    a,b=st.columns(2)
    with a:
        with st.container(border=True):
            st.subheader("Random Forest")
            st.write("Banyak pohon keputusan belajar secara bersamaan. Suara dari pohon-pohon tersebut digabungkan.")
    with b:
        with st.container(border=True):
            st.subheader("XGBoost")
            st.write("Pohon ditambahkan bertahap untuk mengurangi kesalahan model sebelumnya.")
    st.success(f'Model dipilih dari validation macro F1: {m["best_model"]}')
    show_scores(m)
    st.subheader("Eksperimen hyperparameter")
    tuning=pd.DataFrame(m["tuning"])
    tuning["params"]=tuning["params"].map(lambda x:json.dumps(x))
    st.dataframe(tuning,width="stretch",hide_index=True)
    st.caption(f'Baseline kelas terbanyak: accuracy {m["baseline"]["accuracy"]:.2%}; macro F1 {m["baseline"]["f1_macro"]:.2%}. Pemilihan model tidak menggunakan test set.')

def evaluation(m):
    title("Evaluasi model","Lihat kesalahan klasifikasi pada data pengujian yang tidak digunakan untuk training.")
    name=st.selectbox("Model",list(m["results"]),index=list(m["results"]).index(m["best_model"]))
    vals=m["results"][name]
    cols=st.columns(4)
    for col,k,l in zip(cols,["accuracy","precision_macro","recall_macro","f1_macro"],["Accuracy","Precision","Recall","F1-score"]):
        col.metric(l,f"{vals[k]:.2%}")
    cm=np.asarray(m["confusion_matrices"][name])
    fig,ax=plt.subplots(figsize=(8,6))
    im=ax.imshow(cm,cmap="YlGnBu")
    ax.set_xticks(range(len(m["classes"])),m["classes"],rotation=40,ha="right",fontsize=8)
    ax.set_yticks(range(len(m["classes"])),m["classes"],fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",fontsize=8,color="white" if cm[i,j]>cm.max()*.5 else "#273333")
    ax.set_xlabel("Prediksi"); ax.set_ylabel("Aktual")
    fig.colorbar(im,ax=ax,shrink=.75); fig.tight_layout()
    st.pyplot(fig); plt.close(fig)
    st.subheader("Classification report")
    report=pd.DataFrame(m["classification_reports"][name]).T
    st.dataframe(report.style.format("{:.3f}"),width="stretch")
    error=cm.copy(); np.fill_diagonal(error,0)
    i,j=np.unravel_index(np.argmax(error),error.shape)
    if error[i,j]>0:
        st.info(f"Pasangan kesalahan terbanyak: {m['classes'][i]} diprediksi sebagai {m['classes'][j]} ({error[i,j]} karya).")
    st.caption("ROC-AUC: "+f"{vals['roc_auc_macro_ovr']:.3f} (macro one-vs-rest).")

def prediction(m):
    title("Identifikasi karya","Isi informasi katalog. Tidak perlu foto karya seni.")
    st.info("Model hanya mengenali delapan kategori. Hasil prediksi adalah perkiraan statistik, bukan penetapan keaslian/usia karya.")
    examples_df=examples()
    options=["Input manual"]+[f"Data uji #{i+1}" for i in range(len(examples_df))]
    example=st.selectbox("Gunakan contoh dari data uji atau isi manual",options)
    record={} if example==options[0] else examples_df.iloc[options.index(example)-1].to_dict()
    key=options.index(example)
    def initial(field):
        v=record.get(field)
        return None if v is None or pd.isna(v) else float(v)
    name=st.selectbox("Model prediksi", list(m["results"]),index=list(m["results"]).index(m["best_model"]))
    with st.form("predict_"+str(key)):
        medium=st.text_area("Bahan / medium (bahasa Inggris)",value=str(record.get("Medium","")) if pd.notna(record.get("Medium","")) else "",
                            placeholder="Contoh: oil on canvas, bronze, gelatin silver print",height=90)
        national=st.text_input("Kebangsaan seniman (opsional, Inggris)",value=str(record.get("Nationality","")) if pd.notna(record.get("Nationality","")) else "",placeholder="French")
        a,b=st.columns(2)
        year=a.number_input("Tahun pembuatan (opsional)",min_value=1000,max_value=2099,value=int(initial("Artwork Year")) if initial("Artwork Year") else None,step=1)
        birth=b.number_input("Tahun lahir seniman (opsional)",min_value=1000,max_value=2099,value=int(initial("Artist Birth Year")) if initial("Artist Birth Year") else None,step=1)
        values={"Medium":medium,"Nationality":national,"Artwork Year":year,"Artist Birth Year":birth}
        labels=["Tinggi (cm)","Lebar (cm)","Kedalaman (cm)","Panjang (cm)","Diameter (cm)","Keliling (cm)","Berat (kg)","Durasi (detik)"]
        columns=st.columns(2)
        for idx,(field,label) in enumerate(zip(MEASURES,labels)):
            values[field]=columns[idx%2].number_input(label+" · opsional",min_value=0.000001,value=initial(field),format="%.4f")
        submit=st.form_submit_button("Klasifikasikan karya",type="primary",width="stretch")
    if submit:
        try:
            bundle,model=cached_model(name)
            scores=predict(values,bundle,model)
            best=scores.iloc[0]
            st.subheader("Hasil klasifikasi")
            left,right=st.columns([2,1])
            left.success(class_label(best["class"]))
            right.metric("Skor model",f"{best['score']:.1%}")
            st.bar_chart(scores.set_index("class")["score"],horizontal=True)
            if best["score"]<.55:
                st.warning("Model kurang yakin. Tambahkan metadata yang lebih lengkap atau pertimbangkan kategori di luar cakupan.")
            if record:
                st.caption(f"Label aktual contoh uji: {class_label(record['Actual'])}")
            st.caption("Skor adalah keluaran probabilitas model, belum dikalibrasi; bukan jaminan ketepatan.")
        except (ValueError,FileNotFoundError) as exc:
            st.error(str(exc))

def about(m):
    title("Tentang proyek")
    st.write("CultureHeritage AI adalah proyek UAP Pembelajaran Mesin dengan tema Culture. Tujuannya membantu pengenalan kategori karya berdasarkan metadata MoMA.")
    st.markdown(f"**Dataset:** [Museum of Modern Art Collection (Kaggle)]({SOURCE})")
    st.write("Sumber asli: Museum of Modern Art, New York. Snapshot Kaggle 19 Agustus 2020. Model tidak memproses gambar ataupun melakukan penilaian autentikasi karya.")
    st.write("**Batasan:** kategori tidak seimbang, data historis tidak mewakili semua budaya, isian metadata bisa kosong, dan medium berhubungan erat dengan label.")
    st.write("Versi model:",m["versions"])
    st.caption("Erwin Susilowanto · 202510370110013 · Informatika UMM")

with st.sidebar:
    st.markdown('<div class="museum-mark">CultureHeritage</div>',unsafe_allow_html=True)
    st.caption("ARTWORK INTELLIGENCE")
    page=st.radio("Navigasi",["Beranda","Dataset","Model","Evaluasi","Prediksi","Tentang"],label_visibility="collapsed")
    st.divider()
    st.caption("Dataset · MoMA Collection")
    st.caption("Machine Learning UAP")
try:
    m=metrics()
except FileNotFoundError:
    title("CultureHeritage AI")
    st.warning("Model belum dilatih. Jalankan CultureHeritage_Training.ipynb atau pdm run train.")
    st.stop()
{"Beranda":home,"Dataset":dataset,"Model":model_page,"Evaluasi":evaluation,"Prediksi":prediction,"Tentang":about}[page](m)
