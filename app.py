from pathlib import Path
import os
import base64

import altair as alt
from html import escape
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from analysis import LANGUAGES, distribution, language_of, prepare
from model_labels import SENTIMENTS
from youtube import fetch_comments, video_id, video_title

st.set_page_config(page_title="Analisis komentar YouTube", page_icon="◉", layout="wide")
BASE = "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual"
ROOT = Path(__file__).resolve().parent
LOCAL_MODEL = ROOT.parent / "models" / "xlm_roberta_maudy_best"


def setting(name, default=None):
    if name in os.environ:
        return os.environ[name]
    try:
        return st.secrets.get(name, default)
    except StreamlitSecretNotFoundError:
        return default


@st.cache_resource(show_spinner=False)
def load_model(source, revision, backend, _token):
    if backend == "onnx":
        from onnx_model import OnnxModel
        return OnnxModel(source, token=_token, revision=revision)
    if backend != "pytorch":
        raise ValueError("MODEL_BACKEND perlu pytorch atau onnx.")
    from sentiment import SentimentModel
    return SentimentModel(source, token=_token, revision=revision)


def fmt(value):
    return f"{value:,}".replace(",", ".")


def summarize(column, categories, title):
    table = distribution(column, categories)
    st.subheader(title)
    colors = ["#c26571", "#717d94", "#148773"] if title == "Sentimen" else ["#247c8b", "#36719b", "#86659b", "#677a85"]
    chart = alt.Chart(table).mark_bar(cornerRadiusEnd=4, size=18).encode(
        x=alt.X("Persen:Q", title="Persentase komentar (%)", scale=alt.Scale(domain=[0, 100])),
        y=alt.Y("Kategori:N", title=None, sort=list(categories), axis=alt.Axis(labelLimit=150)),
        color=alt.Color("Kategori:N", scale=alt.Scale(domain=list(categories), range=colors), legend=None),
        tooltip=["Kategori:N", "Jumlah:Q", alt.Tooltip("Persen:Q", format=".2f", title="Persentase (%)")],
    ).properties(height=160)
    st.altair_chart(chart, use_container_width=True)
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"Persen": st.column_config.ProgressColumn(
                     "Persentase", min_value=0, max_value=100, format="%.2f%%")})


def render(result):
    frame = result["data"]
    denominator = len(frame)
    st.header("Hasil analisis")
    st.html(f"<h3>{escape(result['source'])}</h3>")
    st.caption(result["coverage"])
    cols = st.columns(3)
    cols[0].metric("Komentar utama", fmt(result["top"]))
    cols[1].metric("Dianalisis", fmt(denominator))
    cols[2].metric("Tersaring saat pembersihan", fmt(result["top"] - denominator))
    st.caption(f"Setiap persentase memakai penyebut {fmt(denominator)} komentar unik setelah pembersihan.")
    left, right = st.columns(2)
    with left:
        summarize(frame["sentimen"], SENTIMENTS, "Sentimen")
    with right:
        summarize(frame["bahasa"], LANGUAGES, "Bahasa")
    st.caption("Bahasa diperkirakan per kata dengan pilihan Indonesia dan Inggris. Bahasa lain dapat keliru masuk salah satu kategori.")
    with st.container(border=True):
        st.subheader("Daftar komentar")
        category = st.radio("Kategori sentimen", ("Semua", *SENTIMENTS), horizontal=True, key="category")
        shown = frame if category == "Semua" else frame[frame["sentimen"].eq(category)]
        st.caption(f"{fmt(len(shown))} komentar · {category}")
        st.dataframe(shown[["comment", "sentimen", "bahasa", "skor_model"]], hide_index=True,
                     column_config={"comment": "Komentar", "sentimen": "Sentimen", "bahasa": "Bahasa",
                                    "skor_model": st.column_config.NumberColumn("Skor model", format="%.3f")},
                     width="stretch")
    st.download_button("Unduh semua hasil (CSV)", frame.to_csv(index=False).encode("utf-8-sig"),
                       file_name="hasil_komentar.csv", mime="text/csv")
    st.caption(f"Checkpoint: {result['model']} · Maksimum {result['max_length']} token per komentar.")


@st.cache_data(show_spinner=False)
def theme_css():
    assets = ROOT / "assets"
    image = base64.b64encode((assets / "bawah-laut.webp").read_bytes()).decode("ascii")
    css = (assets / "tema.css").read_text(encoding="utf-8")
    return css.replace("__LATAR__", f"data:image/webp;base64,{image}")


st.html(f"<style>{theme_css()}</style>")
st.html("""
<header class="laut-judul">
  <div class="laut-copy"><h1>Analisis komentar <span>YouTube</span></h1>
  <p>Ukur sentimen dan bahasa komentar utama pada satu video.</p></div>
  <div class="reef-scene" aria-hidden="true">
    <i class="reef-bubbles"></i><i class="reef-floor"></i>
    <div class="nanas"><i class="mahkota"></i><div class="buah"><i class="jendela"></i><i class="pintu"></i></div></div>
  </div>
</header>
""")
with st.form("analysis"):
    input_url, input_scope = st.columns([1.65, 1])
    with input_url:
        address = st.text_input("Link video", placeholder="https://www.youtube.com/watch?v=…")
    with input_scope:
        scope = st.selectbox("Cakupan pengambilan", ["100 terbaru", "500 terbaru", "1.000 terbaru",
                                                     "Semua komentar utama yang tersedia"])
    st.caption("Pengambilan dimulai dari yang terbaru. Balasan di dalam utas dilewati.")
    submitted = st.form_submit_button("Analisis komentar", type="primary")

if submitted:
    st.session_state.pop("result", None)
    st.session_state.pop("category", None)
    try:
        ident = video_id(address)
        key = setting("YOUTUBE_API_KEY")
        if not key or key == "GANTI_DENGAN_KEY_LO":
            raise ValueError("Tambahkan YOUTUBE_API_KEY ke Secrets untuk membaca video.")
        limit = {"100 terbaru": 100, "500 terbaru": 500, "1.000 terbaru": 1000}.get(scope)
        counter = st.empty()
        try:
            raw, more = fetch_comments(ident, key, limit,
                                       lambda n: counter.caption(f"Mengambil komentar · {fmt(n)} diterima"))
        finally:
            counter.empty()
        try:
            source = video_title(ident, key) or "Judul video tidak tersedia"
        except ValueError:
            source = "Judul video tidak tersedia"
        coverage = (f"Pengambilan dibatasi pada {fmt(len(raw))} komentar utama terbaru."
                    if more else "Semua halaman komentar utama yang tersedia dari API saat pengambilan sudah dibaca.")
        if raw.empty:
            raise ValueError("Video ini belum memiliki komentar utama yang bisa diambil.")
        with st.spinner("Membersihkan teks dan menyaring duplikasi…"):
            frame, top = prepare(raw)
        if frame.empty:
            raise ValueError("Tidak ada komentar utama yang bisa dianalisis setelah penyaringan.")
        source_model = setting("MODEL_SOURCE", str(LOCAL_MODEL))
        if source_model == str(LOCAL_MODEL) and not LOCAL_MODEL.is_dir():
            raise ValueError("Salin folder xlm_roberta_maudy_best ke models di laptop. Untuk deployment, isi MODEL_SOURCE di Streamlit Secrets dengan ID repo model Hugging Face.")
        revision = setting("MODEL_REVISION")
        backend = setting("MODEL_BACKEND", "pytorch")
        model_mode = "CardiffNLP asli" if source_model == BASE else "checkpoint khusus"
        max_length = int(setting("MODEL_MAX_LENGTH", 256 if source_model == BASE else 128))
        if max_length not in (128, 256):
            raise ValueError("MODEL_MAX_LENGTH perlu 128 atau 256 sesuai notebook.")
        with st.spinner("Memuat XLM-RoBERTa. Pemakaian pertama memerlukan unduhan bobot model…"):
            try:
                engine = load_model(source_model, revision, backend, setting("HF_TOKEN"))
            except (OSError, RuntimeError, ImportError, ValueError) as error:
                raise ValueError(f"Model gagal dimuat ({type(error).__name__}). Periksa MODEL_SOURCE, kelengkapan bobot dan tokenizer, koneksi Hugging Face, serta memori server. Lihat pemecahan masalah di README.") from None
        bar = st.progress(0, text="Mengklasifikasikan komentar…")
        labels, scores, languages = [], [], []
        for start in range(0, len(frame), 8):
            batch = frame.iloc[start:start + 8]
            predictions, confidence = engine.predict(batch["clean_text"].tolist(), max_length)
            labels.extend(predictions)
            scores.extend(confidence)
            languages.extend(batch["comment"].map(language_of))
            bar.progress(len(labels) / len(frame), text=f"Dianalisis · {fmt(len(labels))} / {fmt(len(frame))}")
        bar.empty()
        frame = frame.assign(sentimen=labels, bahasa=languages, skor_model=scores)
        st.session_state.result = {"data": frame, "source": source, "coverage": coverage, "top": top,
                                   "model": f"{model_mode} · {source_model} · {backend}", "max_length": max_length}
    except ValueError as error:
        st.error(str(error))
    except (RuntimeError, MemoryError):
        st.error("Analisis terhenti saat memproses data. Periksa kapasitas mesin dan jalankan ulang.")
if "result" in st.session_state:
    with st.container(key="hasil"):
        render(st.session_state.result)
else:
    with st.container(key="modelinfo"):
        st.caption(f"Model yang dikonfigurasi · {setting('MODEL_SOURCE', str(LOCAL_MODEL))}")
