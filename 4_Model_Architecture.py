import streamlit as st

st.set_page_config(
    page_title="Model Architecture",
    page_icon="🏗️",
    layout="wide"
)

st.title("🏗️ Hybrid Swin-ConvNeXt Architecture")

st.markdown("""
### Proposed Deep Learning Architecture

The proposed model combines the strengths of **ConvNeXt** and
**Swin Transformer** architectures for histopathological cancer
classification.

ConvNeXt extracts local tissue patterns while Swin Transformer
captures global contextual relationships.
""")

st.divider()

st.subheader("Architecture Pipeline")

st.code("""
Input Histopathology Image (256×256×3)
                    │
                    ▼
        ConvNeXt Feature Extractor
                    │
                    ▼
         Layer Normalization
                    │
                    ▼
        Swin Transformer Block 1
                    │
                    ▼
        Swin Transformer Block 2
                    │
                    ▼
        Swin Transformer Block 3
                    │
                    ▼
            Feature Fusion
                    │
                    ▼
      Global Average Pooling
                    │
                    ▼
          Dense Layer (1024)
                    │
                    ▼
               Dropout
                    │
                    ▼
         Softmax Classifier
                    │
                    ▼
             5 Output Classes
""")

st.divider()

c1, c2, c3 = st.columns(3)

with c1:
    st.success("""
### ConvNeXt

• Local feature extraction

• Tissue morphology learning

• Spatial pattern analysis

• Efficient convolution design
""")

with c2:
    st.info("""
### Swin Transformer

• Self-attention mechanism

• Long-range dependencies

• Global context learning

• Hierarchical representation
""")

with c3:
    st.warning("""
### Classification Head

• Feature fusion

• Global pooling

• Dense representation

• Softmax prediction
""")

st.divider()

st.subheader("Actual Model Statistics")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Input Size",
        "256×256×3"
    )

with col2:
    st.metric(
        "Classes",
        "5"
    )

with col3:
    st.metric(
        "Parameters",
        "1.56 M"
    )

with col4:
    st.metric(
        "Architecture",
        "Hybrid"
    )

st.divider()

st.subheader("Output Classes")

left, right = st.columns(2)

with left:

    st.success("Colon Adenocarcinoma")
    st.success("Normal Colon Tissue")
    st.success("Lung Adenocarcinoma")

with right:

    st.success("Normal Lung Tissue")
    st.success("Lung Squamous Cell Carcinoma")

st.divider()

st.subheader("Advantages of Proposed Architecture")

st.markdown("""
### Why Hybrid Swin-ConvNeXt?

1. Combines CNN and Transformer strengths

2. Captures both local and global tissue features

3. Improves feature representation

4. Enhances classification accuracy

5. Better generalization capability

6. Suitable for medical image analysis

7. Supports explainable AI techniques

8. Efficient parameter utilization
""")

st.divider()

st.info("""
Research Contribution

The proposed Hybrid Swin-ConvNeXt architecture integrates
convolutional feature extraction with transformer-based
attention mechanisms to improve histopathological cancer
classification performance.
""")