
import os
import numpy as np
import tensorflow as tf
import gradio as gr
from huggingface_hub import hf_hub_download

# ==========================================
# 1. LOAD DUA MODEL DARI HUGGING FACE
# ==========================================

REPO_ID = "wafiarrafai/skin-ai-model"

print("Mengunduh model Skin Type...")

SKIN_MODEL_PATH = hf_hub_download(
    repo_id=REPO_ID,
    filename="finetuned_skin_model.keras"
)

print("Mengunduh model Acne...")

ACNE_MODEL_PATH = hf_hub_download(
    repo_id=REPO_ID,
    filename="acne_model_final.keras"
)

print("Memuat kedua model...")

model = tf.keras.models.load_model(SKIN_MODEL_PATH)
acne_model = tf.keras.models.load_model(ACNE_MODEL_PATH)

print("Skin Type Model berhasil dimuat!")
print("Acne Model berhasil dimuat!")


# ==========================================
# 2. NAMA KELAS
# ==========================================

skin_classes = ["dry", "normal", "oily"]

acne_classes = [
    "mild",
    "moderate",
    "severe",
    "very_severe"
]


# ==========================================
# 3. DATABASE REKOMENDASI SKINCARE
# ==========================================

skincare_database = {
    "dry": {
        "cleanser": "Gentle hydrating cleanser",
        "moisturizer": "Moisturizer dengan ceramide dan glycerin",
        "sunscreen": "Hydrating sunscreen SPF 30+",
        "ingredients": [
            "Ceramide",
            "Glycerin",
            "Hyaluronic Acid"
        ]
    },

    "normal": {
        "cleanser": "Gentle facial cleanser",
        "moisturizer": "Lightweight moisturizer",
        "sunscreen": "Broad-spectrum sunscreen SPF 30+",
        "ingredients": [
            "Niacinamide",
            "Glycerin",
            "Ceramide"
        ]
    },

    "oily": {
        "cleanser": "Gentle foaming cleanser",
        "moisturizer": "Oil-free atau lightweight moisturizer",
        "sunscreen": "Non-comedogenic sunscreen SPF 30+",
        "ingredients": [
            "Niacinamide",
            "Glycerin",
            "Salicylic Acid"
        ]
    }
}


# ==========================================
# 4. FUNGSI REKOMENDASI
# ==========================================

def get_skincare_recommendation(skin_type, acne_level):

    skin = skincare_database[skin_type]

    result = {
        "cleanser": skin["cleanser"],
        "moisturizer": skin["moisturizer"],
        "sunscreen": skin["sunscreen"],
        "ingredients": skin["ingredients"],
        "additional_care": []
    }

    if acne_level == "mild":
        result["additional_care"] = [
            "Pertahankan rutinitas skincare sederhana",
            "Pertimbangkan salicylic acid jika cocok"
        ]

    elif acne_level == "moderate":
        result["additional_care"] = [
            "Gunakan produk acne care secara bertahap",
            "Hindari penggunaan banyak bahan aktif sekaligus"
        ]

    elif acne_level in ["severe", "very_severe"]:
        result["additional_care"] = [
            "Pertimbangkan konsultasi dengan dokter kulit",
            "Hindari mencoba banyak produk aktif tanpa arahan"
        ]

    return result


# ==========================================
# 5. FUNGSI PREPROCESSING
# ==========================================

def preprocess_image(image):

    img = image.convert("RGB")
    img = img.resize((224, 224))

    arr = np.array(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)

    return arr


# ==========================================
# 6. FUNGSI UTAMA SKIN AI
# ==========================================

def skin_ai_app(image):

    if image is None:
        return "Silakan upload foto terlebih dahulu."

    try:

        arr = preprocess_image(image)

        # Prediksi jenis kulit
        skin_pred = model.predict(arr, verbose=0)[0]

        # Prediksi tingkat jerawat
        acne_pred = acne_model.predict(arr, verbose=0)[0]

        if len(skin_pred) != len(skin_classes):
            raise ValueError("Jumlah output model skin type tidak sesuai.")

        if len(acne_pred) != len(acne_classes):
            raise ValueError("Jumlah output model acne tidak sesuai.")

        # Mengambil kelas dengan nilai prediksi tertinggi
        skin_type = skin_classes[np.argmax(skin_pred)]
        acne_level = acne_classes[np.argmax(acne_pred)]

        # Confidence
        skin_confidence = float(np.max(skin_pred)) * 100
        acne_confidence = float(np.max(acne_pred)) * 100

        # Rekomendasi
        recommendation = get_skincare_recommendation(
            skin_type,
            acne_level
        )

        # Hasil analisis
        result = f"""
# 💗 SKIN AI ANALYSIS

## Hasil Analisis

**Jenis Kulit:** {skin_type.upper()}

**Prediksi Kondisi Jerawat:** {acne_level.upper()}

## Confidence Prediksi

- Skin Type: {skin_confidence:.2f}%
- Acne Level: {acne_confidence:.2f}%

---

# 🧴 SKINCARE RECOMMENDATION
"""

        for key, value in recommendation.items():

            result += f"\n### {key.replace('_', ' ').title()}\n"

            if isinstance(value, list):
                for item in value:
                    result += f"- {item}\n"
            else:
                result += f"- {value}\n"

        result += """
---

**Catatan:** Hasil ini merupakan estimasi AI untuk
tujuan edukasi, bukan diagnosis medis.
Confidence bukan ukuran akurasi medis.
Konsultasikan dengan dokter kulit jika diperlukan.
"""

        return result

    except Exception as e:
        return f"Terjadi kesalahan saat analisis: {str(e)}"


# ==========================================
# 7. TAMPILAN GRADIO
# ==========================================

custom_css = """
.gradio-container {
    background: linear-gradient(
        135deg,
        #fff0f6,
        #fce7f3,
        #f3e8ff
    ) !important;
}

h1 {
    color: #db2777 !important;
    text-align: center;
}

.gradio-container button {
    background: #db4b91 !important;
    color: white !important;
    border-radius: 15px !important;
    font-weight: bold !important;
}

.prose, .markdown {
    background: white !important;
    border-radius: 15px !important;
    padding: 18px !important;
}
"""

with gr.Blocks(
    theme=gr.themes.Soft(
        primary_hue="pink",
        secondary_hue="purple",
        neutral_hue="slate"
    ),
    title="Skin AI",
    css=custom_css
) as app:

    gr.Markdown("""
    # 💗 SKIN AI
    ### Your Personal Skincare Assistant

    Upload foto wajah untuk mendapatkan prediksi
    jenis kulit dan kondisi jerawat,
    serta rekomendasi skincare.
    """)

    with gr.Row():

        photo = gr.Image(
            type="pil",
            label="Upload Foto Wajah"
        )

        output = gr.Markdown(
            label="Hasil Analisis"
        )

    analyze_button = gr.Button(
        "✨ Analyze My Skin",
        variant="primary"
    )

    analyze_button.click(
        fn=skin_ai_app,
        inputs=photo,
        outputs=output
    )

    gr.Markdown("""
    ---
    *Skin AI dibuat untuk tujuan edukasi.
    Hasil prediksi bukan pengganti pemeriksaan dokter.*
    """)


# ==========================================
# 8. JALANKAN APLIKASI
# ==========================================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 10000))

    app.launch(
        server_name="0.0.0.0",
        server_port=port
    )
