import streamlit as st
import tensorflow as tf
import numpy as np
import pandas as pd

from PIL import Image
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from io import BytesIO
from datetime import datetime

import cv2
import matplotlib.pyplot as plt

from model_builder import build_hybrid_swin_convnext

# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AI Detection",
    page_icon="🫁",
    layout="wide"
)

# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

# ==========================================
# CLASS NAMES
# ==========================================

CLASS_NAMES = [
    "colon_aca",
    "colon_n",
    "lung_aca",
    "lung_n",
    "lung_scc"
]

CLASS_DISPLAY = {
    "colon_aca": "Colon Adenocarcinoma",
    "colon_n": "Normal Colon Tissue",
    "lung_aca": "Lung Adenocarcinoma",
    "lung_n": "Normal Lung Tissue",
    "lung_scc": "Lung Squamous Cell Carcinoma"
}

# ==========================================
# IMAGE VALIDATION
# ==========================================

def basic_histopathology_check(image_array):

    mean_r = np.mean(image_array[:, :, 0])
    mean_g = np.mean(image_array[:, :, 1])
    mean_b = np.mean(image_array[:, :, 2])

    std = np.std(image_array)

    color_difference = (
        abs(mean_r - mean_g)
        + abs(mean_g - mean_b)
        + abs(mean_r - mean_b)
    )

    if color_difference < 25:
        return False

    if std < 40:
        return False

    return True
def generate_pdf_report(
    diagnosis,
    confidence,
    prediction,
    image_array,
    heatmap_img,
    overlay_img
):

    buffer = BytesIO()

    pdf = canvas.Canvas(buffer)

    pdf.setTitle(
        "AI Histopathology Analysis Report"
    )

    # ==================================
    # PAGE 1 HEADER
    # ==================================

    pdf.setFont(
        "Helvetica-Bold",
        18
    )

    pdf.drawCentredString(
        300,
        800,
        "AI HISTOPATHOLOGY ANALYSIS REPORT"
    )

    pdf.setFont(
        "Helvetica",
        10
    )

    pdf.drawCentredString(
        300,
        780,
        "AI-Assisted Tissue Image Analysis"
    )

    pdf.line(
        50,
        765,
        550,
        765
    )

    pdf.drawString(
        50,
        740,
        f"Date & Time: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}"
    )
    # ==================================
    # UPLOADED IMAGE
    # ==================================

    img_buffer = BytesIO()

    Image.fromarray(
         image_array
    ).save(
         img_buffer,
         format="PNG"
    )

    img_buffer.seek(0)

    pdf.drawString(
        50,
        710,
        "Uploaded Tissue Image"
    )

    pdf.drawImage(
        ImageReader(img_buffer),
        50,
        430,
        width=180,
        height=180,
        preserveAspectRatio=True
    )
    pdf.setFont(
    "Helvetica-Bold",
    14
    )

    pdf.drawString(
        50,
        390,
        "Prediction Result"
    )

    pdf.setFont(
        "Helvetica",
         12
    )

    pdf.drawString(
        70,
        365,
        diagnosis
    )

    pdf.setFont(
        "Helvetica-Bold",
         14
    )

    pdf.drawString(
        50,
        320,
        "Confidence Score"
    )

    pdf.setFont(
        "Helvetica",
         12
    )

    pdf.drawString(
       70,
       295,
       f"{confidence:.2f}%"
    )

    pdf.setFont(
    "Helvetica-Bold",
    14
    )

    pdf.drawString(
       50,
       260,
       "Clinical Status"
    )

    pdf.setFont(
       "Helvetica",
        12
    )

    if "Normal" in diagnosis:

        pdf.drawString(
            70,
            235,
            "No Abnormal Tissue Detected"
        )

    else:

        pdf.drawString(
            70,
            235,
            "Suspicious Cancerous Tissue Detected"
        )

    y = 180

    pdf.drawString(
        50,
        y,
        "Class Probabilities:"
    )

    y -= 30

    for i, class_name in enumerate(CLASS_NAMES):

        pdf.drawString(
            60,
            y,
            f"{CLASS_DISPLAY[class_name]} : {prediction[0][i]*100:.2f}%"
        )

        y -= 25


    pdf.save()

    buffer.seek(0)

    return buffer

def generate_gradcam(
    model,
    input_tensor,
    original_image,
    pred_index
):

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[
            model.get_layer(
                "reshape_3"
            ).output,
            model.output
        ]
    )

    with tf.GradientTape() as tape:

        conv_outputs, predictions = grad_model(
            input_tensor
        )

        loss = predictions[:, pred_index]

    grads = tape.gradient(
        loss,
        conv_outputs
    )

    pooled_grads = tf.reduce_mean(
        grads,
        axis=(0, 1, 2)
    )

    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(
        pooled_grads * conv_outputs,
        axis=-1
    )

    heatmap = heatmap.numpy()

    heatmap = np.maximum(
        heatmap,
        0
    )

    heatmap = heatmap / (
        np.max(heatmap) + 1e-8
    )

    heatmap_uint8 = np.uint8(
        255 * heatmap
    )

    heatmap_resized = cv2.resize(
        heatmap_uint8,
        (
            original_image.shape[1],
            original_image.shape[0]
        ),
        interpolation=cv2.INTER_CUBIC
    )

    heatmap_resized = cv2.GaussianBlur(
        heatmap_resized,
        (21, 21),
        0
    )

    heatmap_color = cv2.applyColorMap(
        heatmap_resized,
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        cv2.cvtColor(
            original_image,
            cv2.COLOR_RGB2BGR
        ),
        0.70,
        heatmap_color,
        0.30,
        0
    )

    return (
        original_image,
        heatmap_color,
        overlay
    )
# ==========================================
# LOAD MODEL
# ==========================================

@st.cache_resource
def load_my_model():

    model = build_hybrid_swin_convnext(
        (256, 256, 3),
        5
    )

    model.load_weights(
        "model/best_model.h5"
    )

    return model

model = load_my_model()

# ==========================================
# HEADER
# ==========================================

st.title("🫁 AI Histopathology Detection")

st.write(
    "Upload a Histopathological Tissue Image for AI-Based Cancer Classification"
)

st.divider()

# ==========================================
# FILE UPLOADER
# ==========================================

uploaded_file = st.file_uploader(
    "Upload Histopathological Image",
    type=["jpg", "jpeg", "png"]
)

# ==========================================
# MAIN SECTION
# ==========================================

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns([1.3, 1])

    with col1:

        st.image(
            image,
            caption="Uploaded Image",
            use_container_width=True
        )

    with col2:

        st.subheader("AI Analysis")

        if st.button(
            "🔍 Analyze Image",
            use_container_width=True
        ):

            image_array = np.array(image)

            if not basic_histopathology_check(
                image_array
            ):

                st.error(
                    """
                    ⚠ Invalid Image Detected

                    Please upload a Histopathological Microscopic Tissue Image.

                    Supported:
                    • Lung Tissue Slides
                    • Colon Tissue Slides

                    Unsupported:
                    • Selfies
                    • Animals
                    • Cars
                    • Simulink Diagrams
                    • Screenshots
                    """
                )

                st.stop()

            img = image.resize(
                (256, 256)
            )

            img = np.array(img)

            img = img / 255.0

            img = np.expand_dims(
                img,
                axis=0
            )

            prediction = model.predict(
                img,
                verbose=0
            )

            predicted_class = np.argmax(
                prediction
            )

            confidence = (
                np.max(prediction)
                * 100
            )

            prediction_name = CLASS_NAMES[
                predicted_class
            ]

            diagnosis = CLASS_DISPLAY[
                prediction_name
            ]
            
            original_img, heatmap_img, overlay_img = generate_gradcam(
              	model,
            	img,
            	image_array,
            	predicted_class
            )
            if confidence < 85:

                st.warning(
                    """
                    Low Confidence Prediction

                    The uploaded image may not belong
                    to the training distribution.

                    Please verify that the image is
                    a histopathological tissue image.
                    """
                )

            if prediction_name in [
                "lung_n",
                "colon_n"
            ]:

                st.success(
                    f"✅ Prediction: {diagnosis}"
                )

            else:

                st.error(
                    f"🚨 Prediction: {diagnosis}"
                )

            st.info(
                f"Confidence: {confidence:.2f}%"
            )

            st.session_state.history.append({
                "Prediction": diagnosis,
                "Confidence (%)": round(
                    confidence,
                    2
                )
            })

            st.subheader(
                "Class Probability Distribution"
            )

            prob_df = pd.DataFrame({

                "Class": [
                    CLASS_DISPLAY[c]
                    for c in CLASS_NAMES
                ],

                "Probability":
                prediction[0]

            })

            st.bar_chart(
                prob_df.set_index(
                    "Class"
                )
            )

            st.subheader(
                "Detailed Probabilities"
            )

            for i, class_name in enumerate(
                CLASS_NAMES
            ):

                st.write(
                    f"{CLASS_DISPLAY[class_name]} : "
                    f"{prediction[0][i]*100:.2f}%"
                )
            pdf_buffer = generate_pdf_report(
            diagnosis,
            confidence,
            prediction,
            image_array,
            heatmap_img,
            overlay_img
            )

            st.download_button(
            label="📄 Download Report",
            data=pdf_buffer,
            file_name="Cancer_Detection_Report.pdf",
            mime="application/pdf"
            )
            
            # ==================================
            # GRAD-CAM VISUALIZATION
            # ==================================

            st.divider()

            st.subheader("🔥 Explainable AI (Grad-CAM++)")

            g1, g2, g3 = st.columns(3)

            with g1:
                st.image(
                    original_img,
                    caption="Original Image",
                    use_container_width=True
                )

            with g2:
                st.image(
                    cv2.cvtColor(
                        heatmap_img,
                        cv2.COLOR_BGR2RGB
                    ),
                    caption="Grad-CAM Heatmap",
                    use_container_width=True
                )

            with g3:
                st.image(
                    cv2.cvtColor(
                        overlay_img,
                        cv2.COLOR_BGR2RGB
                    ),
                    caption="Overlay Visualization",
                    use_container_width=True
                )
            st.info(
                """
                Red/Yellow regions indicate areas receiving
                maximum model attention during prediction.

                Blue regions contribute less to the final decision.
                """
            )
else:

    st.info(
        "Upload an image to begin analysis."
    )

# ==========================================
# HISTORY
# ==========================================

if len(st.session_state.history) > 0:

    st.divider()

    st.subheader(
        "Prediction History"
    )

    history_df = pd.DataFrame(
        st.session_state.history
    )

    st.dataframe(
        history_df,
        use_container_width=True
    )

# ==========================================
# SUPPORTED CLASSES
# ==========================================

st.divider()

st.subheader(
    "Supported Classes"
)

c1, c2, c3, c4, c5 = st.columns(5)

with c1:
    st.success(
        "Colon Adenocarcinoma"
    )

with c2:
    st.success(
        "Normal Colon Tissue"
    )

with c3:
    st.success(
        "Lung Adenocarcinoma"
    )

with c4:
    st.success(
        "Normal Lung Tissue"
    )

with c5:
    st.success(
        "Lung Squamous Cell Carcinoma"
    )

# ==========================================
# DISCLAIMER
# ==========================================

st.divider()

st.warning(
    """
    Medical Disclaimer

    This AI system is intended for
    educational and research purposes only.

    Predictions should not be used
    as a substitute for professional
    medical diagnosis.
    """
)