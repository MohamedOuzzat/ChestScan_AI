import base64
from io import BytesIO

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ---------------------------------------------------------------------------
# Configuration (must match how the models were trained in the notebook)
# ---------------------------------------------------------------------------
CLASS_NAMES = ["NORMAL", "PNEUMONIA"]   # label 0 = NORMAL, label 1 = PNEUMONIA
THRESHOLD = 0.5

MODELS = {
    "CNN": {
        "path": "best_chestscan_cnn.keras",
        "size": (180, 180),
        "preprocess": lambda x: x / 255.0,          # Rescaling(1/255)
    },
    "MobileNetV2": {
        "path": "best_mobilenetv2.keras",
        "size": (224, 224),
        "preprocess": preprocess_input,             # pixels -> [-1, 1]
    },
}

st.set_page_config(page_title="ChestScan AI", page_icon="🫁", layout="wide")


# ---------------------------------------------------------------------------
# Model helpers (unchanged logic)
# ---------------------------------------------------------------------------
@st.cache_resource
def load_model(path):
    return tf.keras.models.load_model(path)


def predict(model_name, image):
    cfg = MODELS[model_name]
    model = load_model(cfg["path"])

    img = image.convert("RGB").resize(cfg["size"], Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32)
    arr = cfg["preprocess"](arr)
    arr = np.expand_dims(arr, axis=0)

    prob = float(model.predict(arr, verbose=0).ravel()[0])   # P(PNEUMONIA)
    label = CLASS_NAMES[int(prob >= THRESHOLD)]
    return label, prob


# ---------------------------------------------------------------------------
# Styling
# Palette: film #070B12, panel #0E1522, edge #1C2940, phosphor #8FE3FF,
# clear #4ADE9B, alert #FF5D6C, text #E7EEF8, muted #8A9BB5
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,700;12..96,800&family=Instrument+Sans:wght@400;500;600&display=swap');

:root{
  --film:#070B12; --panel:#0E1522; --edge:#1C2940; --phos:#8FE3FF;
  --clear:#4ADE9B; --alert:#FF5D6C; --text:#E7EEF8; --muted:#8A9BB5;
}

html, body, .stApp, button, input, textarea, [class*="st-"] { font-family:'Instrument Sans',sans-serif; }
.stApp{
  background:
    radial-gradient(900px 500px at 85% -10%, rgba(143,227,255,.13), transparent 60%),
    radial-gradient(700px 500px at -10% 30%, rgba(61,214,198,.08), transparent 60%),
    var(--film);
  color:var(--text);
}
[data-testid="stHeader"]{ background:transparent; }
.block-container{ max-width:1180px; padding-top:2.2rem; padding-bottom:3rem; }
.stApp p, .stApp label, .stApp span, .stApp li { color:var(--text); }
h1,h2,h3{ font-family:'Bricolage Grotesque',sans-serif !important; color:var(--text) !important; }

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#0A1019 0%,#0C1A28 100%);
  border-right:1px solid var(--edge);
}
[data-testid="stSidebar"] [role="radiogroup"]{ gap:.5rem; }
[data-testid="stSidebar"] [role="radiogroup"] label{
  background:var(--panel); border:1px solid var(--edge); border-radius:12px;
  padding:.65rem .9rem; transition:border-color .2s, box-shadow .2s, background .2s;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover{ border-color:#2D4468; }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){
  border-color:var(--phos); background:rgba(143,227,255,.08);
  box-shadow:0 0 0 1px var(--phos), 0 0 22px rgba(143,227,255,.22);
}
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child{ display:none; }
.side-title{ font-family:'Bricolage Grotesque',sans-serif; font-weight:800; font-size:1.35rem; }
.side-sub{ color:var(--muted); font-size:.85rem; margin:.15rem 0 1rem; }
.side-note{
  border:1px solid #5C4A1A; background:rgba(242,163,58,.08); color:#F6D48A !important;
  border-radius:12px; padding:.8rem .95rem; font-size:.86rem; line-height:1.5; margin-top:1rem;
}

/* ---------- Hero ---------- */
.hero{ display:flex; align-items:center; gap:1.4rem; margin-bottom:1.6rem; }
.hero .lung{
  width:74px; height:74px; border-radius:22px; display:flex; align-items:center; justify-content:center;
  font-size:2.3rem; background:linear-gradient(135deg,rgba(143,227,255,.22),rgba(61,214,198,.12));
  border:1px solid rgba(143,227,255,.4); animation:breathe 4.5s ease-in-out infinite;
}
@keyframes breathe{
  0%,100%{ box-shadow:0 0 0 0 rgba(143,227,255,.0), 0 0 24px rgba(143,227,255,.18); transform:scale(1); }
  50%{ box-shadow:0 0 0 10px rgba(143,227,255,.06), 0 0 42px rgba(143,227,255,.38); transform:scale(1.05); }
}
.hero h1{
  font-size:3rem; font-weight:800; letter-spacing:-.02em; line-height:1; margin:0 0 .45rem 0;
  background:linear-gradient(95deg,#FFFFFF 10%,var(--phos) 55%,#3DD6C6 100%);
  -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent;
}
.hero p{ color:var(--muted); margin:0; font-size:1.05rem; max-width:640px; }

/* ---------- Light-box viewer (the memorable element) ---------- */
.viewer{
  position:relative; border-radius:20px; overflow:hidden; background:#000;
  border:1px solid var(--edge); box-shadow:0 0 0 1px rgba(143,227,255,.08), 0 30px 60px rgba(0,0,0,.55);
}
.viewer img{ display:block; width:100%; max-height:560px; object-fit:contain; filter:contrast(1.05); }
.viewer .c{ position:absolute; width:26px; height:26px; border:2px solid var(--phos); opacity:.9; }
.viewer .c.tl{ top:12px; left:12px; border-right:0; border-bottom:0; border-radius:8px 0 0 0; }
.viewer .c.tr{ top:12px; right:12px; border-left:0; border-bottom:0; border-radius:0 8px 0 0; }
.viewer .c.bl{ bottom:12px; left:12px; border-right:0; border-top:0; border-radius:0 0 0 8px; }
.viewer .c.br{ bottom:12px; right:12px; border-left:0; border-top:0; border-radius:0 0 8px 0; }
.viewer .tag{
  position:absolute; left:50%; bottom:14px; transform:translateX(-50%);
  background:rgba(7,11,18,.78); border:1px solid var(--edge); border-radius:999px;
  padding:.3rem .9rem; font-size:.82rem; color:var(--phos); backdrop-filter:blur(6px);
}
.viewer.scanning::after{
  content:""; position:absolute; left:0; right:0; height:90px; top:-90px;
  background:linear-gradient(180deg,transparent,rgba(143,227,255,.38) 85%,rgba(143,227,255,.9) 100%);
  box-shadow:0 8px 30px rgba(143,227,255,.55); animation:sweep 1.6s linear infinite;
}
.viewer.scanning img{ filter:contrast(1.1) brightness(.9) hue-rotate(-8deg); }
@keyframes sweep{ from{ top:-90px; } to{ top:100%; } }

/* ---------- Empty state ---------- */
.empty{
  border:1.5px dashed #2D4468; border-radius:20px; padding:1.8rem 1.6rem; background:rgba(14,21,34,.6);
}
.empty .t{ font-family:'Bricolage Grotesque',sans-serif; font-weight:700; font-size:1.3rem; margin-bottom:.6rem; }
.empty ol{ margin:0; padding-left:1.2rem; color:var(--muted); line-height:1.9; }

/* ---------- Uploader + button ---------- */
[data-testid="stFileUploaderDropzone"]{
  background:var(--panel); border:1.5px dashed #2D4468; border-radius:18px; transition:all .2s;
}
[data-testid="stFileUploaderDropzone"]:hover{ border-color:var(--phos); box-shadow:0 0 28px rgba(143,227,255,.18); }
.stButton > button{
  position:relative; overflow:hidden; border:none; border-radius:14px; padding:.85rem 1.4rem;
  font-weight:600; font-size:1.02rem; color:#04202B;
  background:linear-gradient(100deg,#8FE3FF 0%,#3DD6C6 100%);
  box-shadow:0 12px 30px rgba(61,214,198,.28); transition:transform .15s, box-shadow .15s;
}
.stButton > button *{ color:#04202B !important; }
.stButton > button:hover{ transform:translateY(-2px); box-shadow:0 16px 38px rgba(61,214,198,.42); }
.stButton > button::before{
  content:""; position:absolute; top:0; left:-60%; width:40%; height:100%;
  background:linear-gradient(100deg,transparent,rgba(255,255,255,.55),transparent);
  transform:skewX(-20deg); transition:left .6s;
}
.stButton > button:hover::before{ left:130%; }
.stButton > button:focus-visible{ outline:3px solid rgba(143,227,255,.6); outline-offset:3px; }

/* ---------- Result cards ---------- */
.res{
  position:relative; border-radius:22px; padding:1.5rem 1.6rem; background:var(--panel);
  border:1px solid var(--edge); border-top:4px solid var(--c);
  box-shadow:0 0 38px var(--glow), 0 20px 44px rgba(0,0,0,.45);
  animation:pop .55s cubic-bezier(.2,.9,.3,1.2) both;
}
@keyframes pop{ from{ opacity:0; transform:translateY(18px) scale(.96); } to{ opacity:1; transform:none; } }
.res .model{ color:var(--muted); font-size:.9rem; font-weight:500; margin-bottom:.9rem; }
.res .row{ display:flex; align-items:center; gap:1.3rem; }
.ring{ position:relative; width:128px; height:128px; flex:none; }
.ring svg{ transform:rotate(-90deg); }
.ring .bg{ stroke:#1C2940; }
.ring .fg{
  stroke:var(--c); stroke-linecap:round; stroke-dasharray:327; stroke-dashoffset:var(--off);
  filter:drop-shadow(0 0 6px var(--c)); animation:fill 1.1s .15s cubic-bezier(.3,.8,.2,1) both;
}
@keyframes fill{ from{ stroke-dashoffset:327; } to{ stroke-dashoffset:var(--off); } }
.ring .pct{
  position:absolute; inset:0; display:flex; flex-direction:column; align-items:center; justify-content:center;
  font-family:'Bricolage Grotesque',sans-serif; font-weight:800; font-size:1.7rem; color:var(--text);
}
.ring .pct small{ font-family:'Instrument Sans',sans-serif; font-weight:500; font-size:.72rem; color:var(--muted); }
.res .verdict{
  font-family:'Bricolage Grotesque',sans-serif; font-weight:800; font-size:2rem; letter-spacing:-.01em;
  color:var(--c); line-height:1.05;
}
.res .hint{ color:var(--muted); font-size:.92rem; margin-top:.35rem; line-height:1.45; }
.bars{ margin-top:1.3rem; display:grid; gap:.65rem; }
.bar{ display:flex; align-items:center; gap:.8rem; font-size:.9rem; }
.bar .n{ width:92px; color:var(--muted); }
.bar .track{ flex:1; height:10px; border-radius:999px; background:#162236; overflow:hidden; }
.bar .fill{
  height:100%; border-radius:999px; width:var(--w); background:var(--bc);
  box-shadow:0 0 12px var(--bc); animation:grow 1s .2s cubic-bezier(.3,.8,.2,1) both;
}
@keyframes grow{ from{ width:0; } to{ width:var(--w); } }
.bar .p{ width:54px; text-align:right; font-weight:600; }

.agree{
  display:flex; align-items:center; gap:.7rem; border-radius:14px; padding:.85rem 1.1rem; margin:1.2rem 0 .2rem;
  border:1px solid var(--ac); background:var(--abg); color:var(--text); animation:pop .5s .25s both;
}
.sec-title{ font-family:'Bricolage Grotesque',sans-serif; font-weight:700; font-size:1.4rem; margin:1.6rem 0 .8rem; }

@media (prefers-reduced-motion: reduce){
  *, *::before, *::after{ animation:none !important; transition:none !important; }
  .ring .fg{ stroke-dashoffset:var(--off); }
}
@media (max-width:760px){
  .hero h1{ font-size:2.1rem; } .res .row{ flex-direction:column; align-items:flex-start; }
}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# HTML builders
# ---------------------------------------------------------------------------
def to_b64(image, max_side=900):
    img = image.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = BytesIO()
    img.save(buf, "JPEG", quality=90)
    return base64.b64encode(buf.getvalue()).decode()


def viewer_html(b64, scanning=False):
    tag = "Scanning lungs..." if scanning else "Chest X-ray"
    cls = "viewer scanning" if scanning else "viewer"
    return (
        f'<div class="{cls}"><img src="data:image/jpeg;base64,{b64}" alt="Uploaded chest X-ray"/>'
        '<div class="c tl"></div><div class="c tr"></div><div class="c bl"></div><div class="c br"></div>'
        f'<div class="tag">{tag}</div></div>'
    )


def result_html(model_name, label, prob):
    is_pn = label == "PNEUMONIA"
    color = "#FF5D6C" if is_pn else "#4ADE9B"
    glow = "rgba(255,93,108,.22)" if is_pn else "rgba(74,222,155,.18)"
    conf = prob if is_pn else 1 - prob
    offset = 327 * (1 - conf)
    hint = (
        "Signs consistent with pneumonia were found. Please have a doctor review this scan."
        if is_pn
        else "No signs of pneumonia were found in this scan."
    )
    return (
        f'<div class="res" style="--c:{color};--glow:{glow};--off:{offset:.1f}">'
        f'<div class="model">{model_name}</div>'
        '<div class="row"><div class="ring">'
        '<svg width="128" height="128" viewBox="0 0 120 120">'
        '<circle class="bg" cx="60" cy="60" r="52" fill="none" stroke-width="10"/>'
        '<circle class="fg" cx="60" cy="60" r="52" fill="none" stroke-width="10"/></svg>'
        f'<div class="pct">{conf:.0%}<small>confidence</small></div></div>'
        f'<div><div class="verdict">{label.capitalize()}</div><div class="hint">{hint}</div></div></div>'
        '<div class="bars">'
        f'<div class="bar"><div class="n">Normal</div><div class="track">'
        f'<div class="fill" style="--w:{(1 - prob) * 100:.1f}%;--bc:#4ADE9B"></div></div>'
        f'<div class="p">{1 - prob:.1%}</div></div>'
        f'<div class="bar"><div class="n">Pneumonia</div><div class="track">'
        f'<div class="fill" style="--w:{prob * 100:.1f}%;--bc:#FF5D6C"></div></div>'
        f'<div class="p">{prob:.1%}</div></div>'
        '</div></div>'
    )


def agreement_html(results):
    labels = {r[0] for r in results.values()}
    if len(labels) == 1:
        return (
            '<div class="agree" style="--ac:#4ADE9B;--abg:rgba(74,222,155,.08)">✅ '
            f'<span>Both models agree: <b>{labels.pop().capitalize()}</b></span></div>'
        )
    return (
        '<div class="agree" style="--ac:#F2A33A;--abg:rgba(242,163,58,.08)">⚠️ '
        '<span>The models disagree. Treat this scan as uncertain and ask a doctor.</span></div>'
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="side-title">🫁 ChestScan AI</div>'
        '<div class="side-sub">Pneumonia screening from chest X-rays</div>',
        unsafe_allow_html=True,
    )
    choice = st.radio("Model", ["MobileNetV2", "CNN", "Compare both"], label_visibility="collapsed")
    st.markdown(
        '<div class="side-note">Educational project. Not a medical device and not a substitute '
        "for a doctor's diagnosis.</div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
st.markdown(
    '<div class="hero"><div class="lung">🫁</div><div>'
    '<h1>ChestScan AI</h1>'
    '<p>Upload a chest X-ray and the model predicts <b>Normal</b> or <b>Pneumonia</b> in seconds.</p>'
    '</div></div>',
    unsafe_allow_html=True,
)

left, right = st.columns([1, 1.05], gap="large")

with left:
    uploaded = st.file_uploader("Chest X-ray image", type=["jpg", "jpeg", "png"])
    viewer_slot = st.empty()
    analyze = False

    if uploaded is not None:
        image = Image.open(uploaded)
        b64 = to_b64(image)
        viewer_slot.markdown(viewer_html(b64), unsafe_allow_html=True)
        st.write("")
        analyze = st.button("Analyze scan", type="primary", use_container_width=True)
    else:
        viewer_slot.markdown(
            '<div class="empty"><div class="t">Start with an X-ray</div><ol>'
            "<li>Choose a model in the sidebar</li>"
            "<li>Drop a JPG or PNG chest X-ray above</li>"
            "<li>Select Analyze scan</li></ol></div>",
            unsafe_allow_html=True,
        )

with right:
    if uploaded is not None and analyze:
        viewer_slot.markdown(viewer_html(b64, scanning=True), unsafe_allow_html=True)

        names = list(MODELS) if choice == "Compare both" else [choice]
        results, errors = {}, {}
        for name in names:
            try:
                results[name] = predict(name, image)
            except Exception as e:
                errors[name] = str(e)

        viewer_slot.markdown(viewer_html(b64), unsafe_allow_html=True)

        st.markdown('<div class="sec-title">Results</div>', unsafe_allow_html=True)
        for name, (label, prob) in results.items():
            st.markdown(result_html(name, label, prob), unsafe_allow_html=True)
            st.write("")
        for name, msg in errors.items():
            st.error(f"{name} failed: {msg}")
        if len(results) == 2:
            st.markdown(agreement_html(results), unsafe_allow_html=True)
    elif uploaded is not None:
        st.markdown(
            '<div class="empty"><div class="t">Ready when you are</div>'
            "<ol><li>Selected model: <b>" + choice + "</b></li>"
            "<li>Select Analyze scan to run the prediction</li></ol></div>",
            unsafe_allow_html=True,
        )