"""
NeuroSense - AI-Powered Autism Risk Screening Tool
Built with Streamlit, Python, and Machine Learning

Features:
- 4-classifier comparison (LR, RF, SVM, Gradient Boosting), SVM selected by AUC
- SHAP KernelExplainer for per-prediction top-5 risk factor explanations
- Three-tier confidence scoring (High / Moderate / Low)
- Model comparison dashboard with ROC curves
- Responsible-AI disclaimer
"""

import streamlit as st
import pandas as pd
import joblib
import numpy as np
import json
from pathlib import Path

# Import custom modules
import config
from data_preprocessing import DataPreprocessor
from visualizations import (
    create_probability_gauge,
    create_feature_importance_chart,
    create_behavioral_score_breakdown,
    create_risk_distribution_chart,
    create_demographic_summary,
    create_comparison_radar,
    create_model_comparison_table,
    create_model_metrics_bar,
    create_roc_curves_chart,
    create_shap_bar_chart,
    create_shap_global_bar,
)
from utils import (
    interpret_prediction,
    format_input_summary,
    export_results_to_dict,
    validate_input_ranges,
    get_disclaimer_text
)

# Page Configuration
st.set_page_config(
    page_title=config.APP_TITLE,
    page_icon=config.APP_ICON,
    layout=config.PAGE_LAYOUT,
    initial_sidebar_state="expanded"
)

# ============================================================================
# PREMIUM CSS THEME
# ============================================================================
st.markdown("""
<style>
/* ── Google Font ─────────────────────────────────────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

/* ── Global overrides ────────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* ── Animated gradient hero header ───────────────────────────────────── */
.hero-container {
    text-align: center;
    padding: 2.5rem 1rem 1.5rem;
    margin-bottom: 1.5rem;
    border-radius: 20px;
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    position: relative;
    overflow: hidden;
    box-shadow: 0 20px 60px rgba(48, 43, 99, 0.4);
}
.hero-container::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -50%;
    width: 200%;
    height: 200%;
    background: radial-gradient(circle, rgba(102, 126, 234, 0.15) 0%, transparent 60%);
    animation: pulse-glow 6s ease-in-out infinite;
}
@keyframes pulse-glow {
    0%, 100% { transform: scale(1); opacity: 0.5; }
    50% { transform: scale(1.1); opacity: 1; }
}
.hero-title {
    font-size: 3.2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #667eea 0%, #a855f7 40%, #ec4899 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    position: relative;
    z-index: 1;
    letter-spacing: -0.02em;
}
.hero-subtitle {
    color: rgba(255, 255, 255, 0.7);
    font-size: 1.1rem;
    font-weight: 400;
    margin-top: 0.5rem;
    position: relative;
    z-index: 1;
    letter-spacing: 0.02em;
}
.hero-badge {
    display: inline-block;
    margin-top: 1rem;
    padding: 0.35rem 1rem;
    background: rgba(102, 126, 234, 0.2);
    border: 1px solid rgba(102, 126, 234, 0.4);
    border-radius: 50px;
    color: #a5b4fc;
    font-size: 0.8rem;
    font-weight: 500;
    position: relative;
    z-index: 1;
    letter-spacing: 0.05em;
}

/* ── Glassmorphism cards ─────────────────────────────────────────────── */
.glass-card {
    background: rgba(255, 255, 255, 0.05);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 16px;
    padding: 1.5rem;
    margin: 0.75rem 0;
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
}
.glass-card:hover {
    border-color: rgba(102, 126, 234, 0.3);
    box-shadow: 0 8px 32px rgba(102, 126, 234, 0.1);
    transform: translateY(-2px);
}

/* ── Risk tier banners ───────────────────────────────────────────────── */
.risk-banner {
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin: 1rem 0;
    position: relative;
    overflow: hidden;
}
.risk-banner::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0; bottom: 0;
    opacity: 0.08;
    border-radius: 16px;
}
.risk-low {
    background: linear-gradient(135deg, #065f46 0%, #047857 100%);
    border: 1px solid rgba(16, 185, 129, 0.3);
    box-shadow: 0 8px 32px rgba(16, 185, 129, 0.2);
}
.risk-moderate {
    background: linear-gradient(135deg, #78350f 0%, #92400e 100%);
    border: 1px solid rgba(245, 158, 11, 0.3);
    box-shadow: 0 8px 32px rgba(245, 158, 11, 0.2);
}
.risk-high {
    background: linear-gradient(135deg, #7f1d1d 0%, #991b1b 100%);
    border: 1px solid rgba(239, 68, 68, 0.3);
    box-shadow: 0 8px 32px rgba(239, 68, 68, 0.2);
}
.risk-banner h2 {
    color: white;
    margin: 0 0 0.25rem 0;
    font-weight: 700;
    font-size: 1.5rem;
}
.risk-banner p {
    color: rgba(255, 255, 255, 0.85);
    margin: 0;
    font-size: 1rem;
}

/* ── Info / warning boxes ────────────────────────────────────────────── */
.info-banner {
    background: linear-gradient(135deg, rgba(59, 130, 246, 0.1) 0%, rgba(139, 92, 246, 0.1) 100%);
    border: 1px solid rgba(99, 102, 241, 0.25);
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin: 1rem 0;
    color: #c7d2fe;
    font-size: 0.95rem;
    line-height: 1.6;
}
.info-banner strong {
    color: #a5b4fc;
}

/* ── Metric cards ────────────────────────────────────────────────────── */
.metric-row {
    display: flex;
    gap: 1rem;
    margin: 1.5rem 0;
}
.metric-card {
    flex: 1;
    background: linear-gradient(135deg, rgba(99, 102, 241, 0.12) 0%, rgba(168, 85, 247, 0.08) 100%);
    border: 1px solid rgba(139, 92, 246, 0.2);
    border-radius: 16px;
    padding: 1.25rem 1.5rem;
    text-align: center;
    transition: all 0.3s ease;
}
.metric-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 40px rgba(139, 92, 246, 0.15);
    border-color: rgba(139, 92, 246, 0.4);
}
.metric-label {
    font-size: 0.8rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: rgba(255, 255, 255, 0.5);
    margin-bottom: 0.5rem;
}
.metric-value {
    font-size: 2rem;
    font-weight: 800;
    background: linear-gradient(135deg, #667eea, #a855f7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

/* ── Buttons ─────────────────────────────────────────────────────────── */
.stButton>button {
    width: 100%;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    color: white;
    font-family: 'Inter', sans-serif;
    font-size: 1.1rem;
    font-weight: 600;
    padding: 0.85rem 2rem;
    border-radius: 12px;
    border: none;
    box-shadow: 0 8px 24px rgba(102, 126, 234, 0.3);
    transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    letter-spacing: 0.02em;
}
.stButton>button:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 36px rgba(102, 126, 234, 0.45);
}

/* ── Sidebar styling ─────────────────────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0c29 0%, #1a1640 100%);
    border-right: 1px solid rgba(102, 126, 234, 0.15);
}
section[data-testid="stSidebar"] .stRadio label {
    font-weight: 500;
    letter-spacing: 0.01em;
}

/* ── Tab styling ─────────────────────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.5rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 10px;
    padding: 0.5rem 1.25rem;
    font-weight: 500;
    font-family: 'Inter', sans-serif;
}

/* ── Dividers ────────────────────────────────────────────────────────── */
hr {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(102, 126, 234, 0.3), transparent);
    margin: 2rem 0;
}

/* ── Footer ──────────────────────────────────────────────────────────── */
.premium-footer {
    text-align: center;
    padding: 2.5rem 1rem;
    margin-top: 2rem;
    border-radius: 16px;
    background: linear-gradient(135deg, rgba(15, 12, 41, 0.6) 0%, rgba(36, 36, 62, 0.6) 100%);
    border: 1px solid rgba(102, 126, 234, 0.1);
}
.premium-footer p {
    margin: 0.3rem 0;
}
.footer-brand {
    font-size: 1.1rem;
    font-weight: 700;
    background: linear-gradient(135deg, #667eea, #a855f7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.footer-tech {
    color: rgba(255, 255, 255, 0.4);
    font-size: 0.85rem;
}
.footer-disclaimer {
    color: rgba(255, 255, 255, 0.3);
    font-size: 0.75rem;
    margin-top: 0.5rem;
}

/* ── Form elements ───────────────────────────────────────────────────── */
.stSelectbox label, .stNumberInput label, .stTextInput label {
    font-weight: 500;
    font-size: 0.9rem;
}

/* ── Animated feature pills ──────────────────────────────────────────── */
.feature-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
    justify-content: center;
    margin: 1rem 0;
}
.feature-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.4rem 0.9rem;
    border-radius: 50px;
    font-size: 0.8rem;
    font-weight: 500;
    border: 1px solid rgba(255, 255, 255, 0.1);
    background: rgba(255, 255, 255, 0.04);
    color: rgba(255, 255, 255, 0.7);
    transition: all 0.3s ease;
}
.feature-pill:hover {
    border-color: rgba(102, 126, 234, 0.4);
    background: rgba(102, 126, 234, 0.1);
    color: #a5b4fc;
}

/* ── Section headers ─────────────────────────────────────────────────── */
.section-header {
    font-size: 1.6rem;
    font-weight: 700;
    margin: 1.5rem 0 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid rgba(102, 126, 234, 0.2);
}

/* hide default header anchor links */
h1 a, h2 a, h3 a { display: none !important; }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# SESSION STATE
# ============================================================================
if 'prediction_made' not in st.session_state:
    st.session_state.prediction_made = False
if 'results' not in st.session_state:
    st.session_state.results = None


# ============================================================================
# LOAD RESOURCES
# ============================================================================
@st.cache_resource
def load_model():
    """Load the trained ML model"""
    try:
        model_path = Path(config.MODEL_PATH)
        if not model_path.exists():
            st.error(f"Model file not found at {model_path}")
            return None
        return joblib.load(model_path)
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

@st.cache_data
def load_comparison_results():
    """Load model comparison results from JSON"""
    try:
        results_path = Path(config.COMPARISON_RESULTS_PATH)
        if not results_path.exists():
            return None
        with open(results_path, "r") as f:
            return json.load(f)
    except Exception as e:
        st.error(f"Error loading comparison results: {str(e)}")
        return None

model = load_model()
comparison_data = load_comparison_results()
preprocessor = DataPreprocessor()


# ============================================================================
# HERO HEADER
# ============================================================================
st.markdown("""
<div class="hero-container">
    <p class="hero-title">🧠 NeuroSense</p>
    <p class="hero-subtitle">AI-Powered Autism Spectrum Disorder Risk Screening</p>
    <div class="feature-row">
        <span class="feature-pill">🤖 SVM Classifier</span>
        <span class="feature-pill">🔬 SHAP Explainability</span>
        <span class="feature-pill">📊 4-Model Comparison</span>
        <span class="feature-pill">🛡️ Responsible AI</span>
    </div>
    <span class="hero-badge">ROC-AUC ≈ 0.90 · SHAP KernelExplainer · Three-Tier Confidence Scoring</span>
</div>
""", unsafe_allow_html=True)


# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    st.markdown("### 📋 Navigation")
    page = st.radio(
        "Go to",
        ["🎯 Assessment", "📊 Model Comparison", "ℹ️ About", "⚙️ How It Works", "⚠️ Disclaimer"],
        index=0,
        label_visibility="collapsed"
    )
    
    st.divider()
    
    st.markdown("### 🧬 Model Info")
    st.markdown("""
    <div style="background: rgba(99,102,241,0.1); border-radius: 12px; padding: 1rem; border: 1px solid rgba(99,102,241,0.2); font-size: 0.85rem; line-height: 1.8;">
        <strong style="color: #a5b4fc;">Classifier:</strong> SVM (GridSearchCV)<br>
        <strong style="color: #a5b4fc;">Selection:</strong> Held-out ROC-AUC<br>
        <strong style="color: #a5b4fc;">Explainer:</strong> SHAP Kernel<br>
        <strong style="color: #a5b4fc;">Risk Tiers:</strong> High · Moderate · Low<br>
        <strong style="color: #a5b4fc;">Questions:</strong> 10 behavioral + demographics
    </div>
    """, unsafe_allow_html=True)
    
    st.divider()
    
    if st.session_state.prediction_made:
        if st.button("🔄 Start New Assessment"):
            st.session_state.prediction_made = False
            st.session_state.results = None
            st.rerun()


# ============================================================================
# HELPER: SHAP per-prediction
# ============================================================================
def compute_shap_for_prediction(model_pipeline, input_df_encoded):
    """
    Run SHAP KernelExplainer on a single prediction and return top-5 risk factors.
    """
    try:
        import shap
        from sklearn.pipeline import Pipeline as SkPipeline
        
        preproc = model_pipeline.named_steps.get("preproc")
        clf = model_pipeline.named_steps.get("clf")
        
        if preproc is None or clf is None:
            return None, None
        
        X_processed = preproc.transform(input_df_encoded)
        
        try:
            num_features = preproc.transformers_[0][2]
            cat_pipeline = preproc.named_transformers_.get("cat")
            if cat_pipeline is not None:
                ohe = cat_pipeline.named_steps["onehot"]
                cat_cols = preproc.transformers_[1][2]
                cat_feature_names = list(ohe.get_feature_names_out(cat_cols))
            else:
                cat_feature_names = []
            feature_names = list(num_features) + cat_feature_names
        except Exception:
            feature_names = [f"feature_{i}" for i in range(X_processed.shape[1])]
        
        background = shap.kmeans(X_processed, min(5, len(X_processed)))
        
        def predict_fn(X_arr):
            return clf.predict_proba(X_arr)[:, 1]
        
        explainer = shap.KernelExplainer(predict_fn, background)
        sv = explainer.shap_values(X_processed, nsamples=100)
        
        return sv[0] if sv.ndim > 1 else sv, feature_names
    except Exception as e:
        st.warning(f"SHAP explanation unavailable: {str(e)}")
        return None, None


# ============================================================================
# PAGE: ASSESSMENT
# ============================================================================
if page == "🎯 Assessment":
    if not st.session_state.prediction_made:
        st.markdown('<p class="section-header">📝 Autism Screening Assessment</p>', unsafe_allow_html=True)
        
        st.markdown("""
        <div class="info-banner">
            Answer the <strong>10 behavioral questions</strong> below based on observed behaviors,
            then provide demographic information. The AI model will generate a risk assessment
            with <strong>SHAP-powered explanations</strong> of the top contributing factors.
        </div>
        """, unsafe_allow_html=True)
        
        with st.form("assessment_form"):
            st.subheader("🎯 Behavioral Assessment (A1-A10)")
            st.caption("Answer based on observed patterns and behaviors")
            
            A_scores = []
            questions = [
                "Does the individual make eye contact during conversation?",
                "Does the individual respond when their name is called?",
                "Does the individual engage in pretend or imaginative play?",
                "Does the individual show interest in other children?",
                "Does the individual point to show interest in something?",
                "Does the individual bring objects to show you?",
                "Does the individual respond to social smiles?",
                "Does the individual notice when others are hurt or upset?",
                "Does the individual imitate others' actions?",
                "Does the individual respond to simple requests?"
            ]
            
            cols = st.columns(2)
            for i in range(1, 11):
                with cols[(i-1) % 2]:
                    score = st.selectbox(
                        f"**Q{i}:** {questions[i-1]}",
                        options=[0, 1],
                        format_func=lambda x: "No" if x == 0 else "Yes",
                        key=f"A{i}",
                        index=0
                    )
                    A_scores.append(score)
            
            st.divider()
            st.subheader("👤 Demographic Information")
            
            col1, col2 = st.columns(2)
            
            with col1:
                gender = st.selectbox("Gender", options=["m", "f"],
                    format_func=lambda x: "Male" if x == "m" else "Female")
                age = st.number_input("Age (in years)", min_value=1, max_value=100, value=25, step=1)
                ethnicity = st.selectbox("Ethnicity",
                    options=["White-European", "Asian", "Middle Eastern", "Black",
                            "South Asian", "Hispanic", "Latino", "Others", "?"], index=0)
                jaundice = st.selectbox("Jaundice at birth?", options=["no", "yes"],
                    format_func=lambda x: x.capitalize())
                family_history = st.selectbox("Family history of ASD?", options=["no", "yes"],
                    format_func=lambda x: x.capitalize())
            
            with col2:
                country = st.text_input("Country of Residence", value="United States",
                    placeholder="Enter country name")
                used_app_before = st.selectbox("Used screening app before?", options=["no", "yes"],
                    format_func=lambda x: x.capitalize())
                age_desc = st.selectbox("Age Group",
                    options=["18 and more", "4-11 years", "12-17 years"])
                relation = st.selectbox("Relation to individual",
                    options=["Self", "Parent", "Relative", "Health care professional"])
            
            st.divider()
            submitted = st.form_submit_button("🔍 Analyze Assessment")
            
            if submitted:
                input_data = {
                    "A1_Score": A_scores[0], "A2_Score": A_scores[1],
                    "A3_Score": A_scores[2], "A4_Score": A_scores[3],
                    "A5_Score": A_scores[4], "A6_Score": A_scores[5],
                    "A7_Score": A_scores[6], "A8_Score": A_scores[7],
                    "A9_Score": A_scores[8], "A10_Score": A_scores[9],
                    "age": float(age), "gender": gender,
                    "ethnicity": ethnicity, "jaundice": jaundice,
                    "austim": family_history, "contry_of_res": country,
                    "used_app_before": used_app_before,
                    "result": float(sum(A_scores)),
                    "age_desc": age_desc, "relation": relation
                }
                
                is_valid, errors = validate_input_ranges(input_data)
                
                if not is_valid:
                    st.error("Input validation failed:")
                    for error in errors:
                        st.error(f"- {error}")
                else:
                    input_df = preprocessor.preprocess_input(input_data)
                    
                    if model is not None:
                        with st.spinner("🤖 AI is analyzing the assessment..."):
                            try:
                                prediction = model.predict(input_df)[0]
                                probability = model.predict_proba(input_df)[0][1] if hasattr(model, "predict_proba") else float(prediction)
                            except Exception:
                                input_df_encoded = input_df.copy()
                                for col in ['jaundice', 'austim', 'used_app_before']:
                                    if col in input_df_encoded.columns:
                                        input_df_encoded[col] = input_df_encoded[col].map({'yes': 1, 'no': 0})
                                input_df_encoded = input_df_encoded[config.ALL_FEATURES]
                                prediction = model.predict(input_df_encoded)[0]
                                probability = model.predict_proba(input_df_encoded)[0][1] if hasattr(model, "predict_proba") else float(prediction)
                            
                            behavioral_score = preprocessor.calculate_behavioral_score(input_data)
                            interpretation = interpret_prediction(probability, behavioral_score)
                            shap_vals, shap_feature_names = compute_shap_for_prediction(model, input_df)
                            
                            st.session_state.results = {
                                'input_data': input_data,
                                'prediction': prediction,
                                'probability': probability,
                                'interpretation': interpretation,
                                'behavioral_score': behavioral_score,
                                'shap_values': shap_vals.tolist() if shap_vals is not None else None,
                                'shap_feature_names': shap_feature_names,
                            }
                            st.session_state.prediction_made = True
                            st.rerun()
                    else:
                        st.error("Model not loaded. Cannot make predictions.")
    
    else:
        # ── RESULTS DISPLAY ─────────────────────────────────────────────
        results = st.session_state.results
        interpretation = results['interpretation']
        risk_level = interpretation['risk_level']
        probability = results['probability']
        
        st.markdown('<p class="section-header">📊 Assessment Results</p>', unsafe_allow_html=True)
        
        # Risk banner
        risk_class = {"Low": "risk-low", "Moderate": "risk-moderate", "High": "risk-high"}[risk_level]
        risk_icon = {"Low": "✅", "Moderate": "⚠️", "High": "🔴"}[risk_level]
        st.markdown(f"""
        <div class="risk-banner {risk_class}">
            <h2>{risk_icon} {risk_level} Risk — Confidence Tier: {risk_level}</h2>
            <p>Prediction Probability: <strong>{probability*100:.1f}%</strong></p>
        </div>
        """, unsafe_allow_html=True)
        
        # Metric cards
        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-card">
                <div class="metric-label">Risk Level</div>
                <div class="metric-value">{risk_level}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Behavioral Score</div>
                <div class="metric-value">{results['behavioral_score']}/10</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Confidence</div>
                <div class="metric-value">{probability*100:.1f}%</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        # Visualizations tabs
        st.markdown('<p class="section-header">📈 Interactive Visualizations</p>', unsafe_allow_html=True)
        
        tab1, tab2, tab3, tab4 = st.tabs([
            "🎯 Risk Analysis", "📊 Behavioral Breakdown",
            "🔬 SHAP Explainability", "👤 Demographics"
        ])
        
        with tab1:
            col1, col2 = st.columns(2)
            with col1:
                st.plotly_chart(create_probability_gauge(probability, risk_level), use_container_width=True)
            with col2:
                st.plotly_chart(create_risk_distribution_chart(probability), use_container_width=True)
        
        with tab2:
            st.plotly_chart(create_behavioral_score_breakdown(results['input_data']), use_container_width=True)
            st.plotly_chart(create_comparison_radar(results['input_data']), use_container_width=True)
        
        with tab3:
            st.markdown("""
            <div class="info-banner">
                <strong>🔬 SHAP KernelExplainer</strong> — Uses game-theoretic Shapley values to explain 
                individual predictions. The chart shows the <strong>top-5 behavioral risk factors</strong>
                driving this specific prediction.
            </div>
            """, unsafe_allow_html=True)
            
            shap_vals = results.get('shap_values')
            shap_names = results.get('shap_feature_names')
            
            if shap_vals is not None and shap_names is not None:
                st.plotly_chart(create_shap_bar_chart(np.array(shap_vals), shap_names, top_n=5),
                              use_container_width=True)
                
                st.markdown("""
                > 🔴 **Red bars** → features increasing ASD risk for this individual  
                > 🟢 **Green bars** → features decreasing ASD risk for this individual  
                > Longer bars = stronger influence on the prediction
                """)
            else:
                st.warning("SHAP explanation could not be computed for this prediction.")
            
            if comparison_data and "top5_shap_features" in comparison_data:
                st.divider()
                st.subheader("🌍 Global Top-5 Risk Factors")
                st.plotly_chart(create_shap_global_bar(comparison_data["top5_shap_features"]),
                              use_container_width=True)
        
        with tab4:
            st.plotly_chart(create_demographic_summary(results['input_data']), use_container_width=True)
        
        st.divider()
        
        # Insights
        st.markdown('<p class="section-header">🤖 AI-Generated Insights</p>', unsafe_allow_html=True)
        
        col_i, col_r = st.columns(2)
        with col_i:
            st.markdown("#### 💡 Key Findings")
            for insight in interpretation['insights']:
                st.markdown(f"- {insight}")
        with col_r:
            st.markdown("#### 📋 Recommendations")
            for rec in interpretation['recommendations']:
                st.markdown(rec)
        
        st.divider()
        
        # Export
        st.markdown('<p class="section-header">💾 Export Results</p>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        with col1:
            export_data = export_results_to_dict(results['input_data'], results['prediction'],
                                                  results['probability'], interpretation)
            st.download_button("📥 Download Results (JSON)",
                data=pd.DataFrame([export_data]).to_json(indent=2),
                file_name="neurosense_results.json", mime="application/json",
                use_container_width=True)
        with col2:
            export_df = pd.DataFrame([{
                'Risk_Level': risk_level,
                'Probability': f"{probability*100:.1f}%",
                'Behavioral_Score': f"{results['behavioral_score']}/10",
                **results['input_data']
            }])
            st.download_button("📥 Download Results (CSV)",
                data=export_df.to_csv(index=False),
                file_name="neurosense_results.csv", mime="text/csv",
                use_container_width=True)


# ============================================================================
# PAGE: MODEL COMPARISON
# ============================================================================
elif page == "📊 Model Comparison":
    st.markdown('<p class="section-header">📊 Model Comparison Dashboard</p>', unsafe_allow_html=True)
    
    if comparison_data is None:
        st.error("Model comparison results not found. Run `python retrain.py` first.")
    else:
        best_model = comparison_data.get('best_model', 'SVM')
        best_auc = comparison_data.get('best_auc', 0)
        num_records = comparison_data.get('num_records', 800)
        
        st.markdown(f"""
        <div class="info-banner">
            Evaluated <strong>4 classifiers</strong> (Logistic Regression, Random Forest, SVM, Gradient Boosting)
            on <strong>{num_records} records</strong> from the AQ-10 behavioral questionnaire dataset.
            Selected <strong>{best_model}</strong> with held-out ROC-AUC = <strong>{best_auc:.4f}</strong>.
        </div>
        """, unsafe_allow_html=True)
        
        # Quick stats
        st.markdown(f"""
        <div class="metric-row">
            <div class="metric-card">
                <div class="metric-label">Classifiers Evaluated</div>
                <div class="metric-value">4</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Best Model</div>
                <div class="metric-value">{best_model}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Best ROC-AUC</div>
                <div class="metric-value">{best_auc:.4f}</div>
            </div>
            <div class="metric-card">
                <div class="metric-label">Records</div>
                <div class="metric-value">{num_records}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        st.divider()
        
        results_list = comparison_data.get("results", [])
        
        st.subheader("📋 Performance Metrics")
        st.plotly_chart(create_model_comparison_table(results_list), use_container_width=True)
        
        st.divider()
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📊 Metrics Comparison")
            st.plotly_chart(create_model_metrics_bar(results_list), use_container_width=True)
        with col2:
            st.subheader("📈 ROC Curves")
            st.plotly_chart(create_roc_curves_chart(results_list), use_container_width=True)
        
        st.divider()
        
        st.subheader("🔬 Top-5 Risk Factors (SHAP KernelExplainer)")
        if "top5_shap_features" in comparison_data:
            col_chart, col_list = st.columns([2, 1])
            with col_chart:
                st.plotly_chart(create_shap_global_bar(comparison_data["top5_shap_features"]),
                              use_container_width=True)
            with col_list:
                st.markdown("#### 🏆 Top Features")
                for i, (fname, imp) in enumerate(comparison_data["top5_shap_features"], 1):
                    st.markdown(f"**{i}.** `{fname}` — {imp:.4f}")


# ============================================================================
# PAGE: ABOUT
# ============================================================================
elif page == "ℹ️ About":
    st.markdown('<p class="section-header">ℹ️ About NeuroSense</p>', unsafe_allow_html=True)
    
    st.markdown("""
    ### What is NeuroSense?
    
    NeuroSense is an **AI-powered autism risk screening tool** designed to assist in the early screening 
    of Autism Spectrum Disorder (ASD) characteristics. Built with cutting-edge machine learning:
    
    - 🤖 **SVM classifier** tuned via GridSearchCV, selected by held-out ROC-AUC
    - 🔬 **SHAP KernelExplainer** surfacing top-5 behavioral risk factors per prediction
    - 📊 **Model comparison dashboard** comparing 4 classifiers with ROC curves
    - 💡 **Three-tier confidence scoring** (High / Moderate / Low) with responsible-AI disclaimer
    
    ### Technology Stack
    
    | Layer | Technologies |
    |-------|-------------|
    | **Core** | Python, Streamlit |
    | **ML** | Scikit-learn (LR, RF, SVM, Gradient Boosting), GridSearchCV |
    | **Explainability** | SHAP KernelExplainer |
    | **Visualization** | Plotly (gauges, ROC curves, SHAP charts) |
    | **Data** | Pandas, NumPy, Imbalanced-learn |
    
    ### Key Highlights
    
    ✅ **4-Classifier Evaluation** — LR, Random Forest, SVM, Gradient Boosting  
    ✅ **SVM Selected by AUC** — Held-out ROC-AUC ≈ 0.90  
    ✅ **SHAP Explainability** — Per-prediction top-5 risk factor explanations  
    ✅ **Three-Tier Confidence** — High / Moderate / Low risk scoring  
    ✅ **Model Comparison Dashboard** — Interactive metrics + ROC curves  
    ✅ **Responsible AI** — Comprehensive disclaimer and ethical guidelines  
    """)


# ============================================================================
# PAGE: HOW IT WORKS
# ============================================================================
elif page == "⚙️ How It Works":
    st.markdown('<p class="section-header">⚙️ How NeuroSense Works</p>', unsafe_allow_html=True)
    
    st.markdown("""
    ### The Pipeline
    
    #### 1️⃣ Data Collection
    - **10 Behavioral Questions** (A1-A10) from the AQ-10 screening questionnaire
    - **Demographic Information**: age, gender, medical history, family background
    
    #### 2️⃣ Preprocessing
    - Feature validation & cleaning
    - StandardScaler for numerics, OneHotEncoder for categoricals
    - RandomOverSampler for class balancing
    
    #### 3️⃣ 4-Classifier Training & Evaluation
    - **Logistic Regression** — linear baseline
    - **Random Forest** — ensemble of decision trees
    - **SVM** — tuned via GridSearchCV (C, gamma) ✅ Selected
    - **Gradient Boosting** — sequential boosting ensemble
    - All evaluated on **held-out ROC-AUC**
    
    #### 4️⃣ SHAP Explainability
    - **SHAP KernelExplainer** computes Shapley values per prediction
    - Surfaces **top-5 behavioral risk factors** for each assessment
    
    #### 5️⃣ Three-Tier Confidence Scoring
    - 🟢 **Low Risk** (< 30%) — Few ASD characteristics observed
    - 🟡 **Moderate Risk** (30-60%) — Some characteristics warrant attention
    - 🔴 **High Risk** (> 60%) — Professional evaluation recommended
    """)


# ============================================================================
# PAGE: DISCLAIMER
# ============================================================================
elif page == "⚠️ Disclaimer":
    st.markdown('<p class="section-header">⚠️ Important Disclaimer</p>', unsafe_allow_html=True)
    st.markdown(get_disclaimer_text())
    
    st.divider()
    
    st.markdown("""
    ### 🔒 Privacy & Data
    
    - ✅ All assessments are processed locally
    - ✅ No data is stored or transmitted to external servers
    - ✅ Results are only saved if you choose to export them
    
    ### ⚠️ Limitations
    
    - Not a replacement for professional diagnosis
    - Based on screening data, not diagnostic criteria
    - Cultural and linguistic factors may affect results
    - Should be used as one part of a comprehensive evaluation
    
    ### 🏥 When to Seek Professional Help
    
    Consult a healthcare professional if:
    - You receive a Moderate or High risk result
    - You have ongoing concerns about development
    - You want a comprehensive diagnostic evaluation
    """)


# ============================================================================
# FOOTER
# ============================================================================
st.markdown("""
<div class="premium-footer">
    <p class="footer-brand">🧠 NeuroSense</p>
    <p class="footer-tech">Machine Learning · Python · Streamlit · SHAP · Scikit-learn</p>
    <p class="footer-disclaimer">For educational and research purposes only · Not a medical diagnostic tool</p>
</div>
""", unsafe_allow_html=True)
