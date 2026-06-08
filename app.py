import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image, UnidentifiedImageError


def _h(html: str) -> str:
    """Strip per-line leading whitespace so Markdown never treats indented HTML as a code block."""
    return "\n".join(line.lstrip() for line in html.strip().splitlines())

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Cat vs Dog Classifier",
    page_icon="🐱🐶",
    layout="centered",
)

# ── Global CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Base ─────────────────────────────────────────────── */
.stApp,[data-testid="stAppViewContainer"]{background:#F9FAFB!important}
[data-testid="stHeader"]{background:#F9FAFB!important}
#MainMenu,footer{visibility:hidden}
.block-container{padding-top:.8rem!important;max-width:1080px!important}

/* ── Hero ─────────────────────────────────────────────── */
.hero{
    background:linear-gradient(135deg,#0D9488 0%,#6D28D9 60%,#8B5CF6 100%);
    border-radius:24px;padding:56px 48px;text-align:center;
    margin-bottom:28px;
    box-shadow:0 10px 36px rgba(13,148,136,.28),0 2px 8px rgba(0,0,0,.08)
}
.hero h1{color:#fff;font-size:3.4rem;font-weight:900;margin:0 0 10px;letter-spacing:-1.5px}
.hero p {color:rgba(255,255,255,.85);font-size:1.2rem;margin:0}
.hero-badges{margin-top:18px;display:flex;gap:10px;justify-content:center;flex-wrap:wrap}
.h-badge{background:rgba(255,255,255,.18);color:#fff;border:1.5px solid rgba(255,255,255,.35);
         border-radius:999px;padding:7px 20px;font-size:.95rem;font-weight:600;
         backdrop-filter:blur(4px)}

/* ── Card ─────────────────────────────────────────────── */
.card{background:#fff;border-radius:20px;padding:30px 34px;
      box-shadow:0 2px 14px rgba(0,0,0,.07);border:1px solid #E5E7EB;margin-bottom:22px}
.card-label{font-size:.82rem;font-weight:800;color:#9CA3AF;
            text-transform:uppercase;letter-spacing:1.8px;margin-bottom:18px}

/* ── Static Pipeline Diagram ──────────────────────────── */
.pipe{display:flex;align-items:center;justify-content:center;gap:0;flex-wrap:wrap;padding:4px 0}
.p-box{display:flex;flex-direction:column;align-items:center;border-radius:16px;
       border:2px solid #E5E7EB;background:#F9FAFB;
       padding:20px 16px;min-width:120px;max-width:144px;text-align:center}
.p-box.t{background:#F0FDF9;border-color:#0D9488}
.p-box.v{background:#F5F3FF;border-color:#8B5CF6}
.p-box.g{background:#F0FDF4;border-color:#22C55E}
.p-icon{font-size:2.6rem;line-height:1}
.p-name{font-size:.78rem;font-weight:800;color:#1F2937;text-transform:uppercase;
        letter-spacing:.7px;margin-top:8px;line-height:1.35}
.p-sub{font-size:.72rem;color:#9CA3AF;margin-top:5px;line-height:1.5}
.p-arr{padding:0 8px;color:#D1D5DB;font-size:1.8rem;flex-shrink:0;font-weight:300}
.p-arr.t{color:#0D9488}.p-arr.v{color:#8B5CF6}.p-arr.g{color:#22C55E}

/* pipeline legend */
.pipe-legend{display:flex;gap:14px;justify-content:center;margin-top:18px;flex-wrap:wrap}
.leg-item{display:flex;align-items:center;gap:6px;font-size:.88rem;color:#6B7280}
.leg-dot{width:10px;height:10px;border-radius:999px;flex-shrink:0}

/* ── Live Pipeline Status Badges ──────────────────────── */
.live{display:flex;gap:8px;margin:0 0 18px;flex-wrap:wrap}
.l-b{flex:1;min-width:82px;border-radius:13px;padding:13px 6px;
     text-align:center;font-size:.75rem;font-weight:800;
     text-transform:uppercase;letter-spacing:.5px;line-height:1.5}
.l-icon{font-size:1.4rem;display:block;margin-bottom:5px}
.ok  {background:#F0FDF9;color:#0D9488;border:2px solid #0D9488}
.fail{background:#FFF1F2;color:#F43F5E;border:2px solid #F43F5E}
.skip{background:#F9FAFB;color:#9CA3AF;border:2px solid #E5E7EB}
.go  {background:#F5F3FF;color:#8B5CF6;border:2px solid #8B5CF6}
.warn{background:#FFFBEB;color:#D97706;border:2px solid #F59E0B}
.done{background:#F0FDF4;color:#16A34A;border:2px solid #22C55E}

/* ── Result Cards ─────────────────────────────────────── */
.res{border-radius:20px;padding:38px 28px;text-align:center;
     transition:transform .15s}
.res.cat {background:linear-gradient(140deg,#ECFDF5,#CCFBF1);border:2.5px solid #0D9488}
.res.dog {background:linear-gradient(140deg,#F5F3FF,#EDE9FE);border:2.5px solid #8B5CF6}
.res.none{background:linear-gradient(140deg,#FFF1F2,#FFE4E6);border:2.5px solid #F43F5E}
.res.unc {background:linear-gradient(140deg,#FFFBEB,#FEF3C7);border:2.5px solid #F59E0B}
.r-em{font-size:5rem;line-height:1;margin-bottom:12px}
.r-t {font-size:2.4rem;font-weight:900;color:#1F2937;margin:0;letter-spacing:-.5px}
.r-d {font-size:1rem;color:#6B7280;margin-top:8px;line-height:1.6}
.pill{display:inline-block;border-radius:999px;padding:8px 28px;
      font-size:1rem;font-weight:700;margin-top:16px;letter-spacing:.2px}
.pill.t{background:#0D9488;color:#fff}
.pill.v{background:#8B5CF6;color:#fff}
.pill.k{background:#1F2937;color:#F9FAFB}

/* ── Scene Detector Tags ──────────────────────────────── */
.s-wrap{margin-top:18px}
.s-tag{display:inline-block;background:#F3F4F6;border:1px solid #E5E7EB;
       border-radius:999px;padding:6px 18px;font-size:.92rem;
       color:#374151;margin:4px 4px;font-weight:500}
.s-tag b{color:#0D9488;font-weight:700}

/* ── Image ────────────────────────────────────────────── */
[data-testid="stImage"] img{
    border-radius:14px!important;
    box-shadow:0 4px 18px rgba(0,0,0,.12)!important;
    width:100%!important
}

/* ── Divider ──────────────────────────────────────────── */
hr{border-color:#F3F4F6!important;margin:18px 0!important}

/* ── File uploader ────────────────────────────────────── */
[data-testid="stFileUploaderDropzone"]{border-radius:14px!important}
</style>
""", unsafe_allow_html=True)


# ── Hero Header ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>🐾 Cat vs Dog Classifier</h1>
    <p>Upload any image — the two-stage AI pipeline detects cats &amp; dogs and rejects everything else.</p>
    <div class="hero-badges">
        <span class="h-badge">🔍 Stage 1 — OOD Gate</span>
        <span class="h-badge">🧠 Stage 2 — Custom CNN</span>
        <span class="h-badge">✅ 89% Test Accuracy</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ── Static Pipeline Diagram ────────────────────────────────────────────────────
st.markdown("""
<div class="card">
    <div class="card-label">⚡ How It Works — 2-Stage Detection Pipeline</div>
    <div class="pipe">
        <div class="p-box">
            <div class="p-icon">📤</div>
            <div class="p-name">Upload</div>
            <div class="p-sub">JPG / PNG<br>any image</div>
        </div>
        <div class="p-arr">›</div>
        <div class="p-box t">
            <div class="p-icon">🔍</div>
            <div class="p-name">Stage 1<br>OOD Gate</div>
            <div class="p-sub">MobileNetV2<br>1 000 classes<br>Top-3 check</div>
        </div>
        <div class="p-arr t">›</div>
        <div class="p-box v">
            <div class="p-icon">🧠</div>
            <div class="p-name">Stage 2<br>Cat / Dog CNN</div>
            <div class="p-sub">Custom CNN<br>89% accuracy<br>≥ 75% threshold</div>
        </div>
        <div class="p-arr v">›</div>
        <div class="p-box g">
            <div class="p-icon">✅</div>
            <div class="p-name">Result</div>
            <div class="p-sub">Cat · Dog<br>Neither<br>Uncertain</div>
        </div>
    </div>
    <div class="pipe-legend">
        <span class="leg-item"><span class="leg-dot" style="background:#0D9488"></span>Stage 1 — blocks cars, humans, food&hellip;</span>
        <span class="leg-item"><span class="leg-dot" style="background:#8B5CF6"></span>Stage 2 — Cat vs Dog classification</span>
        <span class="leg-item"><span class="leg-dot" style="background:#22C55E"></span>Final verdict</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ── Model Loading ──────────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    custom_model = tf.keras.models.load_model("model_catdog.h5")
    mobilenet = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=True,
        weights="imagenet",
    )
    mobilenet.trainable = False
    return custom_model, mobilenet

with st.spinner("Loading AI models…"):
    custom_model, mobilenet = load_models()


# ── Constants ──────────────────────────────────────────────────────────────────
# Domestic cats: ImageNet 281–285 · Dog breeds: ImageNet 151–268
_CATDOG_INDICES: frozenset[int] = frozenset(range(151, 269)) | frozenset(range(281, 286))
CLASS_NAMES          = {0: "Cat", 1: "Dog"}
IMG_SIZE_CUSTOM      = (128, 128)
IMG_SIZE_MOBILENET   = (224, 224)
CONFIDENCE_THRESHOLD = 0.75
MOBILENET_TOP_K      = 3


# ── Helper Functions ───────────────────────────────────────────────────────────
def _to_mobilenet_array(image: Image.Image) -> np.ndarray:
    img = image.convert("RGB").resize(IMG_SIZE_MOBILENET)
    arr = tf.keras.applications.mobilenet_v2.preprocess_input(
        np.array(img, dtype=np.float32)
    )
    return np.expand_dims(arr, axis=0)


def _to_custom_array(image: Image.Image) -> np.ndarray:
    img = image.convert("RGB").resize(IMG_SIZE_CUSTOM)
    arr = np.array(img, dtype=np.float32) / 255.0
    return np.expand_dims(arr, axis=0)


def ood_gate(image: Image.Image) -> tuple[bool, list[str]]:
    """Stage 1 — returns (passes_gate, top_labels)."""
    arr         = _to_mobilenet_array(image)
    preds       = mobilenet.predict(arr, verbose=0)
    top_indices = np.argsort(preds[0])[::-1][:MOBILENET_TOP_K]
    decoded     = tf.keras.applications.mobilenet_v2.decode_predictions(preds, top=MOBILENET_TOP_K)[0]
    top_labels  = [f"{lbl.replace('_', ' ')} ({prob:.1%})" for _, lbl, prob in decoded]
    passes      = any(idx in _CATDOG_INDICES for idx in top_indices)
    return passes, top_labels


# ── Upload Section ─────────────────────────────────────────────────────────────
uploaded_file = st.file_uploader(
    "Upload a cat or dog image to classify",
    type=["jpg", "jpeg", "png"],
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file)
    except UnidentifiedImageError:
        st.error("Could not read this file. Please upload a valid JPG or PNG.")
        st.stop()

    st.markdown("<hr>", unsafe_allow_html=True)
    col1, col2 = st.columns([1, 1], gap="large")

    # ── Left column: image ─────────────────────────────────────────────────────
    with col1:
        st.markdown('<div class="card-label">🖼️ &nbsp;Uploaded Image</div>', unsafe_allow_html=True)
        st.image(image, use_container_width=True)

    # ── Right column: analysis ─────────────────────────────────────────────────
    with col2:
        with st.spinner("Running 2-stage pipeline…"):
            # Stage 1 — OOD Gate
            passes_gate, top_labels = ood_gate(image)

            # Stage 2 — Custom CNN (only when gate passes)
            pred_class, confidence = None, None
            if passes_gate:
                arr  = _to_custom_array(image)
                pred = custom_model.predict(arr, verbose=0)
                pred_class = int(np.argmax(pred, axis=1)[0])
                confidence = float(np.max(pred))

        # ── Determine outcome ──────────────────────────────────────────────────
        if not passes_gate:
            outcome = "none"
        elif confidence < CONFIDENCE_THRESHOLD:
            outcome = "unc"
        else:
            outcome = "cat" if pred_class == 0 else "dog"

        # ── Live pipeline badge states ─────────────────────────────────────────
        gate_cls  = "ok"   if passes_gate else "fail"
        gate_icon = "✅"   if passes_gate else "❌"
        gate_lbl  = "Passed" if passes_gate else "Blocked"

        if not passes_gate:
            cnn_cls, cnn_icon, cnn_lbl = "skip", "⏭️", "Skipped"
        elif confidence < CONFIDENCE_THRESHOLD:
            cnn_cls, cnn_icon, cnn_lbl = "warn", "⚠️", f"{confidence:.0%}"
        else:
            cnn_cls, cnn_icon, cnn_lbl = "go",   "🧠", f"{confidence:.0%}"

        _R = {
            "cat":  ("done", "🐱", "Cat"),
            "dog":  ("done", "🐶", "Dog"),
            "none": ("fail", "🚫", "Rejected"),
            "unc":  ("warn", "❓", "Uncertain"),
        }
        res_cls, res_icon, res_lbl = _R[outcome]

        # ── Result card HTML ───────────────────────────────────────────────────
        # _h() strips per-line leading whitespace — prevents Markdown from
        # treating indented HTML as a fenced code block (4-space rule).
        if outcome == "cat":
            result_card = _h(f"""
<div class="res cat">
<div class="r-em">🐱</div>
<div class="r-t">Cat</div>
<div class="r-d">The model is confident this is a <strong>cat</strong>.</div>
<div class="pill t">Confidence &nbsp;{confidence:.1%}</div>
</div>""")

        elif outcome == "dog":
            result_card = _h(f"""
<div class="res dog">
<div class="r-em">🐶</div>
<div class="r-t">Dog</div>
<div class="r-d">The model is confident this is a <strong>dog</strong>.</div>
<div class="pill v">Confidence &nbsp;{confidence:.1%}</div>
</div>""")

        elif outcome == "none":
            result_card = _h("""
<div class="res none">
<div class="r-em">🚫</div>
<div class="r-t">Neither Cat Nor Dog</div>
<div class="r-d">Stage 1 blocked this image — no cat or dog class appeared in MobileNetV2's top-3 predictions. The custom CNN was <strong>not consulted</strong>.</div>
<div class="pill k">Rejected at Stage 1</div>
</div>""")

        else:  # uncertain
            result_card = _h(f"""
<div class="res unc">
<div class="r-em">❓</div>
<div class="r-t">Uncertain</div>
<div class="r-d">An animal was detected by Stage 1, but the CNN's confidence ({confidence:.1%}) is below the {CONFIDENCE_THRESHOLD:.0%} threshold.</div>
<div class="pill k">Low Confidence</div>
</div>""")

        # ── Scene detector tag chips ───────────────────────────────────────────
        tags_html = "".join(f'<span class="s-tag">{lbl}</span>' for lbl in top_labels)

        # ── Render all analysis HTML in one block ──────────────────────────────
        st.markdown(_h(f"""
<div class="card-label">🔬 &nbsp;Pipeline Analysis</div>
<div class="live">
<div class="l-b ok"><span class="l-icon">📤</span>Uploaded</div>
<div class="l-b {gate_cls}"><span class="l-icon">{gate_icon}</span>OOD Gate<br>{gate_lbl}</div>
<div class="l-b {cnn_cls}"><span class="l-icon">{cnn_icon}</span>CNN<br>{cnn_lbl}</div>
<div class="l-b {res_cls}"><span class="l-icon">{res_icon}</span>Result<br>{res_lbl}</div>
</div>
{result_card}
<div class="s-wrap">
<div class="card-label" style="margin-bottom:8px">🔍 &nbsp;Scene Detector — Top {MOBILENET_TOP_K} Detections</div>
<div>{tags_html}</div>
</div>
"""), unsafe_allow_html=True)
