
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from huggingface_hub import hf_hub_download

# =========================
# PAGE CONFIGURATION
# =========================

st.set_page_config(
    page_title="Skin AI",
    page_icon="💗",
    layout="wide",
    initial_sidebar_state="collapsed"
)

REPO_ID = "wafiarrafai/skin-ai-model"

SKIN_CLASSES = ["dry", "normal", "oily"]
ACNE_CLASSES = ["mild", "moderate", "severe", "very_severe"]

SKINCARE_DATABASE = {
    "dry": {
        "cleanser": "Gentle hydrating cleanser",
        "moisturizer": "Moisturizer dengan ceramide dan glycerin",
        "sunscreen": "Hydrating sunscreen SPF 30+",
        "ingredients": ["Ceramide", "Glycerin", "Hyaluronic Acid"],
    },
    "normal": {
        "cleanser": "Gentle facial cleanser",
        "moisturizer": "Lightweight moisturizer",
        "sunscreen": "Broad-spectrum sunscreen SPF 30+",
        "ingredients": ["Niacinamide", "Glycerin", "Ceramide"],
    },
    "oily": {
        "cleanser": "Gentle foaming cleanser",
        "moisturizer": "Oil-free atau lightweight moisturizer",
        "sunscreen": "Non-comedogenic sunscreen SPF 30+",
        "ingredients": ["Niacinamide", "Glycerin", "Salicylic Acid"],
    },
}


# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

/* MAIN BACKGROUND */

.stApp {
    background: #0c0e19;
    color: #ffffff;
}

.block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* TEXT */

h1, h2, h3, p, label {
    color: #ffffff !important;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: white;
    margin-bottom: 18px;
}

.main-title span {
    color: #ec4899;
}

.subtitle {
    font-size: 23px;
    font-weight: 750;
    margin-top: 18px;
}

.description {
    font-size: 18px;
    line-height: 1.7;
    color: #e5e7eb;
}

/* UPLOAD BOX */

[data-testid="stFileUploader"] {
    background: #1d2938;
    border: 1px solid #344255;
    border-radius: 7px;
    padding: 10px;
}

[data-testid="stFileUploader"] section {
    background: #1d2938;
    border: none;
}

[data-testid="stFileUploader"] button {
    background: linear-gradient(90deg, #ec4899, #db2777);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 800;
}

[data-testid="stFileUploaderDropzoneInstructions"] {
    color: white !important;
}

/* BUTTONS */

.stButton > button {
    width: 100%;
    min-height: 58px;
    border-radius: 11px;
    font-size: 18px;
    font-weight: 800;
    border: none;
}

.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #e91e83, #d81b75);
    color: white;
}

.stButton > button[kind="primary"]:hover {
    background: #f052a0;
    color: white;
    border: none;
}

.stButton > button[kind="secondary"] {
    background: #4b5563;
    color: white;
}

.stButton > button[kind="secondary"]:hover {
    background: #64748b;
    color: white;
}

/* RESULT CARDS */

.result-card {
    background: #1d2938;
    border: 1px solid #344255;
    border-radius: 13px;
    padding: 22px;
    margin: 10px 0;
}

.result-label {
    color: #f9a8d4;
    font-size: 15px;
    font-weight: 700;
}

.result-value {
    color: white;
    font-size: 25px;
    font-weight: 800;
    margin-top: 8px;
}

.section-title {
    color: #f472b6;
    font-size: 23px;
    font-weight: 800;
    margin-top: 25px;
}

hr {
    border-color: #374151;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# =========================
# MODEL LOADING
# =========================

@st.cache_resource(show_spinner="Loading AI models...")
def load_models():

    skin_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="finetuned_skin_model.keras"
    )

    acne_path = hf_hub_download(
        repo_id=REPO_ID,
        filename="acne_model_final.keras"
    )

    skin_model = tf.keras.models.load_model(skin_path)
    acne_model = tf.keras.models.load_model(acne_path)

    return skin_model, acne_model


# =========================
# IMAGE PROCESSING
# =========================

def preprocess_image(image):

    image = image.convert("RGB").resize((224, 224))

    arr = np.asarray(image, dtype=np.float32)

    return np.expand_dims(arr, axis=0)


# =========================
# RECOMMENDATION
# =========================

def get_recommendation(skin_type, acne_level):

    skin = SKINCARE_DATABASE[skin_type]

    if acne_level == "mild":
        additional = [
            "Pertahankan rutinitas skincare sederhana",
            "Pertimbangkan salicylic acid jika cocok"
        ]

    elif acne_level == "moderate":
        additional = [
            "Gunakan produk acne care secara bertahap",
            "Hindari penggunaan banyak bahan aktif sekaligus"
        ]

    else:
        additional = [
            "Pertimbangkan konsultasi dengan dokter kulit",
            "Hindari mencoba banyak produk aktif tanpa arahan"
        ]

    return skin, additional


# =========================
# CLEAR UPLOAD CALLBACK
# =========================

def clear_upload():
    st.session_state["face_upload"] = None


# =========================
# HEADER
# =========================

st.markdown("""
<div class="main-title">
    💗 SKIN AI
</div>

<div class="subtitle">
    Your Personal Skincare Assistant
</div>

<p class="description">
    Discover your skin type and acne condition using Artificial Intelligence.
</p>

<p class="description">
    Upload your face photo below to start your skin analysis.
</p>
""", unsafe_allow_html=True)


# =========================
# IMAGE UPLOAD
# =========================

uploaded = st.file_uploader(
    "📷 Upload Your Face Photo",
    type=["jpg", "jpeg", "png", "webp"],
    key="face_upload",
    label_visibility="visible"
)


image = None

if uploaded is not None:

    try:
        image = Image.open(uploaded).convert("RGB")

        st.image(
            image,
            caption="Your Uploaded Face Photo",
            use_container_width=True
        )

    except Exception:
        st.error("Foto tidak dapat dibuka. Silakan upload foto lain.")


# =========================
# ANALYZE BUTTON
# =========================

if st.button(
    "✨ ANALYZE MY SKIN",
    type="primary",
    use_container_width=True
):

    if image is None:

        st.warning("Please upload your face photo first!")

    else:

        try:

            with st.spinner(
                "💗 Analyzing your skin... Please wait."
            ):

                skin_model, acne_model = load_models()

                arr = preprocess_image(image)

                skin_pred = skin_model.predict(
                    arr,
                    verbose=0
                )[0]

                acne_pred = acne_model.predict(
                    arr,
                    verbose=0
                )[0]

                if len(skin_pred) != len(SKIN_CLASSES):
                    raise ValueError(
                        "Jumlah output model skin type tidak sesuai."
                    )

                if len(acne_pred) != len(ACNE_CLASSES):
                    raise ValueError(
                        "Jumlah output model acne tidak sesuai."
                    )

                skin_type = SKIN_CLASSES[
                    int(np.argmax(skin_pred))
                ]

                acne_level = ACNE_CLASSES[
                    int(np.argmax(acne_pred))
                ]

                skin_conf = float(np.max(skin_pred)) * 100
                acne_conf = float(np.max(acne_pred)) * 100

                skin_info, additional = get_recommendation(
                    skin_type,
                    acne_level
                )

            # RESULTS

            st.markdown("---")

            st.markdown(
                '<div class="section-title">💗 YOUR SKIN ANALYSIS RESULTS</div>',
                unsafe_allow_html=True
            )

            col1, col2 = st.columns(2)

            with col1:

                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">SKIN TYPE</div>
                    <div class="result-value">{skin_type.upper()}</div>
                    <p>Confidence: {skin_conf:.2f}%</p>
                </div>
                """, unsafe_allow_html=True)

            with col2:

                st.markdown(f"""
                <div class="result-card">
                    <div class="result-label">ACNE CONDITION</div>
                    <div class="result-value">
                        {acne_level.upper().replace("_", " ")}
                    </div>
                    <p>Confidence: {acne_conf:.2f}%</p>
                </div>
                """, unsafe_allow_html=True)

            # SKINCARE RECOMMENDATIONS

            st.markdown("""
            <div class="section-title">
                🧴 SKINCARE RECOMMENDATION
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="result-card">
                <p><b>🧼 Cleanser</b><br>
                {skin_info['cleanser']}</p>

                <p><b>💧 Moisturizer</b><br>
                {skin_info['moisturizer']}</p>

                <p><b>☀️ Sunscreen</b><br>
                {skin_info['sunscreen']}</p>

                <p><b>✨ Recommended Ingredients</b><br>
                {", ".join(skin_info['ingredients'])}</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("### 💗 Additional Care")

            for item in additional:
                st.markdown(f"- {item}")

            st.info(
                "Catatan: Hasil ini merupakan estimasi AI untuk tujuan "
                "edukasi, bukan diagnosis medis. Confidence bukan ukuran "
                "akurasi medis. Konsultasikan dengan dokter kulit "
                "jika diperlukan."
            )

        except Exception as exc:

            st.error(
                f"Terjadi kesalahan saat analisis: {exc}"
            )


# =========================
# CLEAR IMAGE BUTTON
# =========================

st.button(
    "🗑️ Clear Image",
    type="secondary",
    use_container_width=True,
    on_click=clear_upload
)


# =========================
# FOOTER
# =========================

st.markdown("---")

st.markdown("""
<p style="text-align:center; color:#9ca3af;">
    💗 Skin AI | Your Personal Skincare Assistant
</p>
<p style="text-align:center; color:#9ca3af; font-size:13px;">
    Skin AI is designed for educational purposes.
    Results are not a substitute for medical diagnosis.
</p>
""", unsafe_allow_html=True)
