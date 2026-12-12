import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from huggingface_hub import hf_hub_download

st.set_page_config(page_title="Skin AI", page_icon="💗", layout="wide")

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

@st.cache_resource(show_spinner="Mengunduh dan memuat model AI...")
def load_models():
    skin_path = hf_hub_download(repo_id=REPO_ID, filename="finetuned_skin_model.keras")
    acne_path = hf_hub_download(repo_id=REPO_ID, filename="acne_model_final.keras")
    skin_model = tf.keras.models.load_model(skin_path)
    acne_model = tf.keras.models.load_model(acne_path)
    return skin_model, acne_model


def preprocess_image(image: Image.Image):
    image = image.convert("RGB").resize((224, 224))
    arr = np.asarray(image, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def get_recommendation(skin_type, acne_level):
    skin = SKINCARE_DATABASE[skin_type]
    additional = []
    if acne_level == "mild":
        additional = ["Pertahankan rutinitas skincare sederhana", "Pertimbangkan salicylic acid jika cocok"]
    elif acne_level == "moderate":
        additional = ["Gunakan produk acne care secara bertahap", "Hindari penggunaan banyak bahan aktif sekaligus"]
    else:
        additional = ["Pertimbangkan konsultasi dengan dokter kulit", "Hindari mencoba banyak produk aktif tanpa arahan"]
    return skin, additional


st.markdown("""
<style>
.stApp {background: linear-gradient(135deg, #fff0f6 0%, #fce7f3 55%, #f3e8ff 100%);}
.block-container {max-width: 1100px; padding-top: 2rem;}
h1 {color: #db2777; text-align: center;}
.stButton > button {background: #db4b91; color: white; border: 0; border-radius: 12px; font-weight: 700;}
</style>
""", unsafe_allow_html=True)

st.title("💗 SKIN AI")
st.subheader("Your Personal Skincare Assistant")
st.write("Upload foto wajah untuk mendapatkan prediksi jenis kulit dan kondisi jerawat, serta rekomendasi skincare.")

uploaded = st.file_uploader("Upload Foto Wajah", type=["jpg", "jpeg", "png", "webp"])
if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Foto yang akan dianalisis", use_container_width=True)
    if st.button("✨ Analyze My Skin", use_container_width=True):
        try:
            with st.spinner("Sedang menganalisis foto. Pertama kali mungkin perlu waktu untuk memuat model..."):
                skin_model, acne_model = load_models()
                arr = preprocess_image(image)
                skin_pred = skin_model.predict(arr, verbose=0)[0]
                acne_pred = acne_model.predict(arr, verbose=0)[0]
                if len(skin_pred) != len(SKIN_CLASSES):
                    raise ValueError("Jumlah output model skin type tidak sesuai.")
                if len(acne_pred) != len(ACNE_CLASSES):
                    raise ValueError("Jumlah output model acne tidak sesuai.")
                skin_type = SKIN_CLASSES[int(np.argmax(skin_pred))]
                acne_level = ACNE_CLASSES[int(np.argmax(acne_pred))]
                skin_conf = float(np.max(skin_pred)) * 100
                acne_conf = float(np.max(acne_pred)) * 100
                skin_info, additional = get_recommendation(skin_type, acne_level)

            st.success("Analisis selesai!")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Jenis Kulit", skin_type.upper())
                st.caption(f"Confidence prediksi: {skin_conf:.2f}%")
            with col2:
                st.metric("Prediksi Kondisi Jerawat", acne_level.upper().replace("_", " "))
                st.caption(f"Confidence prediksi: {acne_conf:.2f}%")

            st.markdown("## 🧴 SKINCARE RECOMMENDATION")
            st.markdown(f"**Cleanser:** {skin_info['cleanser']}")
            st.markdown(f"**Moisturizer:** {skin_info['moisturizer']}")
            st.markdown(f"**Sunscreen:** {skin_info['sunscreen']}")
            st.markdown("**Ingredients:** " + ", ".join(skin_info["ingredients"]))
            st.markdown("**Additional care:**")
            for item in additional:
                st.markdown(f"- {item}")
            st.info("Catatan: Hasil ini merupakan estimasi AI untuk tujuan edukasi, bukan diagnosis medis. Confidence bukan ukuran akurasi medis. Konsultasikan dengan dokter kulit jika diperlukan.")
        except Exception as exc:
            st.error(f"Terjadi kesalahan saat analisis: {exc}")
else:
    st.info("Silakan unggah foto wajah terlebih dahulu.")

st.divider()
st.caption("Skin AI dibuat untuk tujuan edukasi. Hasil prediksi bukan pengganti pemeriksaan dokter.")
