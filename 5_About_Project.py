import streamlit as st

st.title("📖 About Project")

st.markdown("""
This project presents a **Hybrid SwinConvNeXt Architecture** for
**Histopathological Lung Cancer Detection** using Deep Learning.

The system combines the strengths of ConvNeXt and Swin Transformer
to achieve high classification accuracy while maintaining model interpretability
through Grad-CAM++.
""")

st.markdown("---")

st.subheader("Project Objective")

st.info("""
To develop an AI-assisted diagnostic system capable of automatically
classifying histopathological lung tissue images into different cancer categories,
thereby supporting pathologists in faster and more reliable diagnosis.
""")

st.markdown("---")

st.subheader("Key Features")

col1, col2 = st.columns(2)

with col1:
    st.success("Hybrid SwinConvNeXt Architecture")
    st.success("Grad-CAM++ Explainability")
    st.success("98.28% Classification Accuracy")

with col2:
    st.success("Weighted AUC: 0.999")
    st.success("5-Fold Cross Validation")
    st.success("Medical Image Classification")

st.markdown("---")

st.subheader("Dataset Information")

st.write("""
**Dataset Used:** LC25000 Histopathological Dataset

The dataset contains histopathological lung tissue images categorized into:

• Lung Adenocarcinoma (LUAD)

• Lung Squamous Cell Carcinoma (LUSC)

• Normal Lung Tissue
""")

st.markdown("---")

st.subheader("Technologies Used")

col1, col2, col3 = st.columns(3)

with col1:
    st.info("Python")

with col2:
    st.info("TensorFlow / Keras")

with col3:
    st.info("Streamlit")

col4, col5, col6 = st.columns(3)

with col4:
    st.info("ConvNeXt")

with col5:
    st.info("Swin Transformer")

with col6:
    st.info("Grad-CAM++")

st.markdown("---")

st.subheader("Performance Summary")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Accuracy", "98.28%")

with col2:
    st.metric("Precision", "0.98")

with col3:
    st.metric("Recall", "0.98")

with col4:
    st.metric("AUC", "0.999")

st.markdown("---")

st.subheader("Future Scope")

st.write("""
• Integration with real hospital diagnostic systems

• Multi-class cancer detection for additional cancer types

• Cloud deployment for remote accessibility

• Real-time pathology assistance

• Enhanced explainable AI visualization
""")

st.markdown("---")

st.subheader("Project Information")

st.write("""
**Project Title:** AI-Assisted Histopathological Lung Cancer Detection using Hybrid SwinConvNeXt

**Department:** Electronics and Telecommunication Engineering

**Academic Year:** 2025–2026

**Project Type:** Final Year Major Project
""")

st.success("Developed for academic research and educational purposes.")