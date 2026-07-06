# 🧠 NeuroSense - AI-Powered Autism Risk Screening Tool

An intelligent, AI-driven application built with Python and Streamlit for autism-related risk screening. Evaluates 4 classifiers (Logistic Regression, Random Forest, SVM, Gradient Boosting) and selects SVM by held-out ROC-AUC. Features SHAP KernelExplainer for per-prediction top-5 risk factor explanations, three-tier confidence scoring (High / Moderate / Low), and a model comparison dashboard.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.31.0-red.svg)
![ML](https://img.shields.io/badge/ML-Scikit--learn-orange.svg)
![SHAP](https://img.shields.io/badge/Explainability-SHAP-purple.svg)
![License](https://img.shields.io/badge/License-Educational-green.svg)

## ✨ Features

- 🤖 **4-Classifier Evaluation** — Logistic Regression, Random Forest, SVM, Gradient Boosting
- 🏆 **SVM Selected by AUC** — Held-out ROC-AUC ≈ 0.90 used as selection criterion
- 🔬 **SHAP KernelExplainer** — Surfaces top-5 behavioral risk factors per prediction
- 📊 **Model Comparison Dashboard** — Metrics table, grouped bars, and ROC curves
- 💡 **Three-Tier Confidence Scoring** — High / Moderate / Low risk classification
- 🔄 **Data Preprocessing Pipeline** — Robust validation, feature engineering, class balancing
- 📥 **Export Capabilities** — Download results in JSON or CSV format
- 🎨 **Modern UI/UX** — Professional design with gradient headers and animations
- ⚠️ **Responsible AI** — Comprehensive disclaimer and ethical guidelines

## 🚀 Quick Start

### Installation

```bash
# Clone or navigate to project directory
cd Autism-Prediction-using-ML-main

# Install dependencies
pip install -r requirements.txt
```

### Retraining the Model (optional)

```bash
# Retrain all 4 classifiers, select by AUC, run SHAP
python retrain.py
```

### Running the Application

```bash
# Launch the Streamlit app
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## 📁 Project Structure

```
Autism-Prediction-using-ML-main/
├── app.py                          # Main Streamlit application
├── retrain.py                      # Training script (4 classifiers, SHAP, AUC selection)
├── config.py                       # Configuration and constants
├── data_preprocessing.py           # Data validation and preprocessing
├── visualizations.py               # Interactive Plotly charts + SHAP + dashboard
├── utils.py                        # Helper functions and interpretation
├── requirements.txt                # Python dependencies
├── best_autism_model.pkl            # Trained SVM model (selected by AUC)
├── model_comparison_results.json   # Comparison metrics + SHAP + ROC data
├── train.csv                       # AQ-10 behavioral questionnaire dataset (800 records)
├── Autism Prediction.ipynb          # Original exploratory notebook
└── README.md                       # This file
```

## 🎯 How It Works

### 1. Assessment Input
- **10 Behavioral Questions** (A1-A10) based on the AQ-10 screening questionnaire
- **6 Demographic Fields** including age, gender, and medical history

### 2. 4-Classifier Evaluation
- **Logistic Regression** — linear baseline
- **Random Forest** — ensemble of decision trees
- **SVM** — tuned via GridSearchCV (C, gamma) ✅ Selected by AUC
- **Gradient Boosting** — sequential boosting ensemble
- All evaluated on **held-out ROC-AUC**

### 3. SHAP Explainability
- **SHAP KernelExplainer** computes Shapley values per prediction
- Surfaces **top-5 behavioral risk factors** for each individual
- Global feature importance across all test predictions

### 4. Three-Tier Confidence Scoring
- 🟢 **Low Risk** (< 30%) — Few ASD characteristics observed
- 🟡 **Moderate Risk** (30-60%) — Some characteristics warrant attention
- 🔴 **High Risk** (> 60%) — Professional evaluation recommended

### 5. Model Comparison Dashboard
- Interactive metrics table (Accuracy, Precision, Recall, F1, AUC)
- Grouped bar chart for side-by-side comparison
- Overlay ROC curves for all 4 classifiers

## 📊 Model Performance

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|-------|----------|-----------|--------|-----|---------|
| **SVM** ✅ | 0.7937 | 0.4912 | 0.8750 | 0.6292 | **0.9009** |
| Logistic Regression | 0.8125 | 0.5208 | 0.7812 | 0.6250 | 0.8948 |
| Random Forest | 0.8562 | 0.6286 | 0.6875 | 0.6567 | 0.8916 |
| Gradient Boosting | 0.8250 | 0.5526 | 0.6562 | 0.6000 | 0.8713 |

## 🛠️ Technology Stack

### Core
- **Python 3.8+** - Programming language
- **Streamlit** - Web application framework

### Machine Learning
- **Scikit-learn** - ML models, pipelines, GridSearchCV
- **SHAP** - KernelExplainer for model interpretability
- **Imbalanced-learn** - RandomOverSampler for class balancing
- **Joblib** - Model serialization

### Data & Visualization
- **Pandas** - Data manipulation
- **NumPy** - Numerical operations
- **Plotly** - Interactive charts (gauges, ROC curves, SHAP bars)
- **Seaborn / Matplotlib** - Additional plotting

## ⚠️ Important Disclaimer

**NeuroSense is a screening tool for educational and research purposes only.**

- ❌ NOT a medical diagnostic system
- ❌ NOT a replacement for professional evaluation
- ✅ For educational and awareness purposes
- ✅ Should be used alongside professional consultation

**Always consult qualified healthcare professionals for proper diagnosis and treatment.**

## 🔒 Privacy & Security

- ✅ All processing happens locally
- ✅ No data transmitted to external servers
- ✅ Results only saved if you export them
- ✅ No personal information stored

## 📝 License

This project is for educational and research purposes only. Not intended for commercial use or medical diagnosis.

---

**Built with ❤️ using Machine Learning | Python | Streamlit | Scikit-learn | SHAP**

*For educational and research purposes only • Not a medical diagnostic tool*
