"""
retrain.py – Train & compare 4 classifiers, select by held-out ROC-AUC,
             run SHAP KernelExplainer, and persist artefacts.

Outputs
-------
best_autism_model.pkl          – best pipeline (selected by AUC)
model_comparison_results.json  – per-model metrics + ROC curve data
"""

import warnings
warnings.filterwarnings("ignore")

import json
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import RandomOverSampler

# ── paths ───────────────────────────────────────────────────────────────
DATA_PATH   = Path(__file__).parent / "train.csv"
MODEL_PATH  = Path(__file__).parent / "best_autism_model.pkl"
RESULTS_PATH = Path(__file__).parent / "model_comparison_results.json"

# ── load data ───────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
print(f"Loaded dataset: {df.shape[0]} records, {df.shape[1]} columns")

TARGET = "Class/ASD"

# Separate features / target
feature_cols = [c for c in df.columns if c not in [TARGET, "ID"]]
X = df[feature_cols]
y = df[TARGET]

# Identify column types
num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
cat_cols = X.select_dtypes(include=["object"]).columns.tolist()

print(f"Numeric features ({len(num_cols)}): {num_cols}")
print(f"Categorical features ({len(cat_cols)}): {cat_cols}")

# ── preprocessor ────────────────────────────────────────────────────────
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), num_cols),
        ("cat", Pipeline([
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
        ]), cat_cols),
    ],
    remainder="drop"
)

ros = RandomOverSampler(random_state=42)

# ── train / test split ──────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print(f"\nTrain: {X_train.shape[0]}  |  Test: {X_test.shape[0]}")

# ── define classifiers ──────────────────────────────────────────────────
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42),
    "SVM":                 None,  # will be tuned via GridSearchCV below
    "Gradient Boosting":   GradientBoostingClassifier(n_estimators=200, random_state=42),
}

# ── train & evaluate ────────────────────────────────────────────────────
trained_models = {}
results = []

for name, clf in models.items():
    print(f"\nTraining {name} ...")

    if name == "SVM":
        # GridSearchCV to tune SVM hyperparameters (optimize for AUC)
        svm_pipe = ImbPipeline([
            ("preproc", preprocessor),
            ("ros", ros),
            ("clf", SVC(probability=True, random_state=42)),
        ])
        param_grid = {
            "clf__C": [0.1, 1, 5, 10, 50],
            "clf__gamma": ["scale", "auto", 0.01, 0.1],
            "clf__kernel": ["rbf"],
        }
        grid = GridSearchCV(
            svm_pipe, param_grid, scoring="roc_auc",
            cv=5, n_jobs=-1, refit=True, verbose=0,
        )
        grid.fit(X_train, y_train)
        pipe = grid.best_estimator_
        print(f"  Best SVM params: {grid.best_params_}")
        print(f"  CV AUC: {grid.best_score_:.4f}")
    else:
        pipe = ImbPipeline([
            ("preproc", preprocessor),
            ("ros", ros),
            ("clf", clf),
        ])
        pipe.fit(X_train, y_train)

    y_pred  = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    auc  = roc_auc_score(y_test, y_proba)

    fpr, tpr, _ = roc_curve(y_test, y_proba)

    print(f"  Acc={acc:.4f}  Prec={prec:.4f}  Rec={rec:.4f}  F1={f1:.4f}  AUC={auc:.4f}")
    print(classification_report(y_test, y_pred))

    trained_models[name] = pipe
    results.append({
        "Model":     name,
        "Accuracy":  round(acc, 4),
        "Precision": round(prec, 4),
        "Recall":    round(rec, 4),
        "F1":        round(f1, 4),
        "ROC_AUC":   round(auc, 4),
        "fpr":       fpr.tolist(),
        "tpr":       tpr.tolist(),
    })

results_df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False)
print("\n══════════════════ Model Comparison (sorted by AUC) ══════════════════")
print(results_df[["Model", "Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]].to_string(index=False))

# ── select best by AUC ──────────────────────────────────────────────────
best_name = results_df.iloc[0]["Model"]
best_pipe = trained_models[best_name]
best_auc  = results_df.iloc[0]["ROC_AUC"]
print(f"\n✅  Best model by held-out AUC: {best_name}  (AUC = {best_auc})")

# ── SHAP KernelExplainer (on a background sample) ──────────────────────
print("\nRunning SHAP KernelExplainer …")
import shap

# Build a wrapper that works on the preprocessed numpy array
preproc_pipe = Pipeline(best_pipe.steps[:1])  # just the preprocessor
X_test_processed = preproc_pipe.transform(X_test)

# Get feature names after preprocessing
ohe = preprocessor.named_transformers_["cat"].named_steps["onehot"]
processed_feature_names = num_cols + list(ohe.get_feature_names_out(cat_cols))

# Use a small background set for KernelExplainer
background = shap.kmeans(X_test_processed, 20)

def model_predict(X_arr):
    """Predict probabilities for class 1 from raw numpy array."""
    return best_pipe.named_steps["clf"].predict_proba(X_arr)[:, 1]

explainer = shap.KernelExplainer(model_predict, background)
# Explain the full test set (or a sample for speed)
sample_size = min(50, len(X_test_processed))
shap_values = explainer.shap_values(X_test_processed[:sample_size])

# Identify top-5 most important features across all explanations
mean_abs_shap = np.abs(shap_values).mean(axis=0)
top5_idx = np.argsort(mean_abs_shap)[-5:][::-1]
top5_features = [(processed_feature_names[i], round(float(mean_abs_shap[i]), 4)) for i in top5_idx]

print("Top-5 behavioral risk factors (mean |SHAP|):")
for fname, imp in top5_features:
    print(f"  {fname}: {imp}")

# ── save artefacts ──────────────────────────────────────────────────────
joblib.dump(best_pipe, MODEL_PATH)
print(f"\n💾  Model saved → {MODEL_PATH}")

# Save comparison + SHAP info
output = {
    "best_model": best_name,
    "best_auc": float(best_auc),
    "results": results,
    "top5_shap_features": top5_features,
    "feature_names": processed_feature_names,
    "num_records": int(df.shape[0]),
}
with open(RESULTS_PATH, "w") as f:
    json.dump(output, f, indent=2)

print(f"📊  Comparison results saved → {RESULTS_PATH}")
print("\nDone ✅")
