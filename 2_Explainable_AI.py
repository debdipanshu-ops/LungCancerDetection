import streamlit as st

st.set_page_config(
    page_title="Explainable AI",
    page_icon="🔥",
    layout="wide"
)

st.title("🔥 Explainable AI Dashboard")

st.markdown("""
### Grad-CAM++ Visual Explanation System

This module provides visual explanations for predictions made by the
Hybrid Swin-ConvNeXt architecture.

Grad-CAM++ highlights image regions that contribute most strongly to
the classification decision, improving model transparency and trust.
""")

st.divider()

st.subheader("Explainability Workflow")

st.code("""
Histopathology Image
        ↓
Hybrid Swin-ConvNeXt
        ↓
Feature Extraction
        ↓
Grad-CAM++
        ↓
Attention Heatmap
        ↓
Visual Interpretation
""")

st.divider()

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("Original Image")
    st.info(
        """
        Upload a Histopathological image
        in the Detection page.

        Original image will appear here
        after Grad-CAM integration.
        """
    )

with col2:
    st.subheader("AI Heatmap")
    st.warning(
        """
        Grad-CAM++ Heatmap

        Highlights regions receiving
        maximum model attention.
        """
    )

with col3:
    st.subheader("Overlay Result")
    st.success(
        """
        Original Image + Heatmap

        Used for visual interpretation.
        """
    )

st.divider()

st.subheader("Sample Interpretation")

st.info(
    """
    Highlighted regions indicate
    image areas that strongly
    influenced the classification.

    These regions can be compared
    with pathological tissue patterns.
    """
)

st.divider()

st.subheader("Why Explainable AI Matters")

c1, c2, c3, c4 = st.columns(4)

with c1:
    st.success("Transparency")

with c2:
    st.success("Clinical Trust")

with c3:
    st.success("Error Analysis")

with c4:
    st.success("Research Validation")

st.divider()

st.subheader("Benefits of Grad-CAM++")

st.markdown("""
1. Improves trust in AI predictions

2. Highlights suspicious tissue regions

3. Supports pathologist interpretation

4. Detects model attention patterns

5. Enhances transparency

6. Improves explainability
""")

st.divider()

st.subheader("Technical Details")

left, right = st.columns(2)

with left:
    st.info("""
Architecture

• ConvNeXt Backbone

• Swin Transformer Blocks

• Feature Fusion

• Dense Classification Head

• 5-Class Output
""")

with right:
    st.info("""
Supported Classes

• Colon Adenocarcinoma

• Normal Colon Tissue

• Lung Adenocarcinoma

• Normal Lung Tissue

• Lung Squamous Cell Carcinoma
""")

st.divider()

st.warning(
    """
    Research Note

    Grad-CAM++ visualizations are intended
    to assist interpretation of model behavior.

    They should not be considered a substitute
    for expert pathological diagnosis.
    """
)