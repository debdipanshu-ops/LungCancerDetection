import streamlit as st

st.set_page_config(
    page_title="AI Lung Cancer Detection",
    page_icon="🫁",
    layout="wide"
)

# ==========================
# CUSTOM CSS
# ==========================

st.markdown("""
<style>

.main{
    background-color:#050816;
}

.block-container{
    padding-top:2rem;
    max-width:95%;
}

.hero-title{
    font-size:58px;
    font-weight:800;
    line-height:1.15;
    color:white;
}

.hero-pink{
    color:#ff4d8d;
}

.hero-subtitle{
    color:#c2c8d8;
    font-size:24px;
    line-height:1.6;
}

.metric-box{
    background:#091327;
    border:1px solid #1b2f52;
    border-radius:20px;
    padding:25px;
    text-align:center;
}

.metric-value{
    font-size:42px;
    font-weight:700;
    color:white;
}

.metric-label{
    color:#b7bfd0;
}

.quote-box{
    background:linear-gradient(
    135deg,
    #07122c,
    #0b1634
    );
    border-left:5px solid #2fff8a;
    border-radius:20px;
    padding:30px;
}

.nav-title{
    color:white;
    font-size:24px;
    font-weight:700;
}

.small-badge{
    display:inline-block;
    padding:10px 18px;
    border-radius:25px;
    border:1px solid #ff4d8d;
    color:#ff4d8d;
    font-weight:700;
}

.section-title{
    color:white;
    font-size:42px;
    font-weight:700;
}

.feature-card{
    background:#0a1730;
    border:1px solid #1f2f55;
    border-radius:18px;
    padding:20px;
}

</style>
""", unsafe_allow_html=True)

# ==========================
# HEADER
# ==========================

st.markdown("""
<div class='nav-title'>
🫁 AI Lung Cancer Detection
</div>
""", unsafe_allow_html=True)

st.write("Hybrid SwinConvNeXt Architecture")

st.markdown("<br>", unsafe_allow_html=True)

# ==========================
# HERO SECTION
# ==========================

left,right = st.columns([1.4,1])

with left:

    st.markdown("""
    <div class='small-badge'>
    AI-POWERED HEALTHCARE
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.markdown("""
    <div class='hero-title'>
    AI-Assisted Histopathological <br>
    <span class='hero-pink'>
    Lung Cancer Detection
    </span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class='hero-subtitle'>
    Hybrid SwinConvNeXt Architecture for Intelligent
    Cancer Classification and Explainable AI
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    st.success(
        "98.28% Classification Accuracy | AUC 0.999 | Explainable AI Enabled"
    )

with right:

    st.image(
        "assets/lung_banner.jpg",
        use_container_width=True
    )

st.markdown("<br>", unsafe_allow_html=True)

# ==========================
# METRICS
# ==========================

c1,c2,c3,c4 = st.columns(4)

with c1:
    st.markdown("""
    <div class='metric-box'>
    <div class='metric-value'>98.28%</div>
    <div class='metric-label'>Accuracy</div>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class='metric-box'>
    <div class='metric-value'>0.999</div>
    <div class='metric-label'>AUC Score</div>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class='metric-box'>
    <div class='metric-value'>0.98</div>
    <div class='metric-label'>F1 Score</div>
    </div>
    """, unsafe_allow_html=True)

with c4:
    st.markdown("""
    <div class='metric-box'>
    <div class='metric-value'>5-Fold</div>
    <div class='metric-label'>Validation</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==========================
# QUOTE SECTION
# ==========================

st.markdown("""
<div class='quote-box'>

<h2 style='color:white'>
💡 Engineering & Healthcare
</h2>

<p style='font-size:22px;color:white'>
"The convergence of engineering and medicine is transforming healthcare from reactive treatment to intelligent diagnosis."
</p>

<p style='color:#ff4d8d;font-size:20px'>
— Biomedical AI Research Perspective
</p>


</div>
""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ==========================
# PROJECT OVERVIEW
# ==========================

st.subheader("🚀 Project Overview")

st.info("""
This project uses a Hybrid SwinConvNeXt Deep Learning Architecture
for automated Histopathological Lung Cancer Detection.

• ConvNeXt Feature Extraction

• Swin Transformer Attention

• Grad-CAM++ Explainability

• 5-Fold Cross Validation

• High Classification Accuracy
""")

st.markdown("<br>", unsafe_allow_html=True)

# ==========================
# TECHNOLOGY STACK
# ==========================

st.subheader("⚙️ Technology Stack")

t1,t2,t3,t4 = st.columns(4)

with t1:
    st.success("TensorFlow")

with t2:
    st.success("ConvNeXt")

with t3:
    st.success("Swin Transformer")

with t4:
    st.success("Grad-CAM++")

st.markdown("<br>", unsafe_allow_html=True)

# ==========================
# FEATURES
# ==========================

st.subheader("✨ Key Features")

f1,f2 = st.columns(2)

with f1:
    st.success("AI-Assisted Cancer Detection")
    st.success("Histopathology Analysis")
    st.success("Explainable AI")

with f2:
    st.success("Medical Decision Support")
    st.success("Real-Time Prediction")
    st.success("High Accuracy")

st.markdown("<br>", unsafe_allow_html=True)

# ==========================
# FOOTER
# ==========================

st.markdown("---")

st.caption(
    "AI-Assisted Histopathological Lung Cancer Detection | Hybrid SwinConvNeXt Architecture | 2025-26"
)
# =====================================
# WORKFLOW SECTION
# =====================================

st.markdown("---")

st.subheader("🚀 AI Detection Workflow")

c1,c2,c3,c4 = st.columns(4)

with c1:
    st.info("📤 Upload Image")

with c2:
    st.info("🧠 AI Analysis")

with c3:
    st.info("📊 Classification")

with c4:
    st.info("🔥 Explainable AI")

# =====================================
# QUICK START
# =====================================

st.markdown("---")

st.subheader("⚡ Quick Start")

st.success("""
1️⃣ Open Detection Page

2️⃣ Upload Histopathological Image

3️⃣ Click Analyze Image

4️⃣ View Prediction Result

5️⃣ Explore Explainable AI Visualization
""")

# =====================================
# TEAM SECTION
# =====================================

st.markdown("---")

st.subheader("👨‍💻 Development Team")

t1,t2,t3,t4 = st.columns(4)

with t1:
    st.info("""
    Abhilash Saikia

    ETC Engineering
    """)

with t2:
    st.info("""
    Dhrubajyoti Das

    ETC Engineering
    """)

with t3:
    st.info("""
    Dipanshu Deb

    ETC Engineering
    """)

with t4:
    st.info("""
    Gautam Das

    ETC Engineering
    """)

# =====================================
# GUIDE
# =====================================

st.markdown("---")

st.subheader("🎓 Project Guide")

st.success("""
Mr. Pranjal Das

Department of Electronics & Telecommunication Engineering

Project Supervisor
""")

# =====================================
# CALL TO ACTION
# =====================================

st.markdown("---")

st.header("🫁 Ready To Analyze?")

st.write(
    "Upload a Histopathological Lung Image and let AI assist in lung cancer detection."
)

st.button("🚀 Go To Detection Page")

# =====================================
# FOOTER
# =====================================

st.markdown("---")

st.caption(
    "© 2025-26 | AI-Assisted Histopathological Lung Cancer Detection | Hybrid SwinConvNeXt"
)