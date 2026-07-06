"""
Interactive visualization utilities for NeuroSense
"""
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import config


def create_probability_gauge(probability, risk_level):
    """
    Create a gauge chart showing prediction probability
    
    Args:
        probability: Prediction probability (0-1)
        risk_level: Risk level string (Low/Moderate/High)
        
    Returns:
        plotly.graph_objects.Figure
    """
    # Determine color based on risk level
    if risk_level == "Low":
        color = config.COLOR_SCHEME["success"]
    elif risk_level == "Moderate":
        color = config.COLOR_SCHEME["warning"]
    else:
        color = config.COLOR_SCHEME["danger"]
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=probability * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"Risk Probability - {risk_level} Risk", 'font': {'size': 24}},
        delta={'reference': 50},
        gauge={
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': color},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 30], 'color': '#E8F5E9'},
                {'range': [30, 60], 'color': '#FFF9C4'},
                {'range': [60, 100], 'color': '#FFEBEE'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 80
            }
        }
    ))
    
    fig.update_layout(
        height=300,
        margin=dict(l=20, r=20, t=60, b=20),
        paper_bgcolor="white",
        font={'color': "darkblue", 'family': "Arial"}
    )
    
    return fig


def create_feature_importance_chart(model, feature_names):
    """
    Create horizontal bar chart of feature importances
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names: List of feature names
        
    Returns:
        plotly.graph_objects.Figure
    """
    if not hasattr(model, 'feature_importances_'):
        return None
    
    importances = model.feature_importances_
    
    # Create DataFrame for easier sorting
    df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=True)
    
    fig = go.Figure(go.Bar(
        x=df['Importance'],
        y=df['Feature'],
        orientation='h',
        marker=dict(
            color=df['Importance'],
            colorscale='Blues',
            showscale=True,
            colorbar=dict(title="Importance")
        ),
        text=df['Importance'].round(3),
        textposition='auto',
    ))
    
    fig.update_layout(
        title="Feature Importance Analysis",
        xaxis_title="Importance Score",
        yaxis_title="Features",
        height=500,
        margin=dict(l=20, r=20, t=60, b=20),
        template=config.PLOTLY_THEME
    )
    
    return fig


def create_behavioral_score_breakdown(input_data):
    """
    Create bar chart showing individual behavioral scores
    
    Args:
        input_data: dict with A1-A10 scores
        
    Returns:
        plotly.graph_objects.Figure
    """
    scores = [input_data[f"A{i}_Score"] for i in range(1, 11)]
    questions = [f"Q{i}" for i in range(1, 11)]
    
    colors = [config.COLOR_SCHEME["danger"] if s == 1 else config.COLOR_SCHEME["success"] 
              for s in scores]
    
    fig = go.Figure(go.Bar(
        x=questions,
        y=scores,
        marker=dict(color=colors),
        text=scores,
        textposition='auto',
    ))
    
    fig.update_layout(
        title="Behavioral Assessment Breakdown (A1-A10 Scores)",
        xaxis_title="Assessment Questions",
        yaxis_title="Score (0 or 1)",
        yaxis=dict(range=[0, 1.2]),
        height=400,
        margin=dict(l=20, r=20, t=60, b=20),
        template=config.PLOTLY_THEME
    )
    
    return fig


def create_risk_distribution_chart(probability):
    """
    Create a pie chart showing risk distribution
    
    Args:
        probability: Prediction probability (0-1)
        
    Returns:
        plotly.graph_objects.Figure
    """
    risk_prob = probability * 100
    no_risk_prob = (1 - probability) * 100
    
    fig = go.Figure(data=[go.Pie(
        labels=['ASD Risk', 'No ASD Risk'],
        values=[risk_prob, no_risk_prob],
        hole=.4,
        marker=dict(colors=[config.COLOR_SCHEME["danger"], config.COLOR_SCHEME["success"]]),
        textinfo='label+percent',
        textfont_size=14
    )])
    
    fig.update_layout(
        title="Risk Distribution",
        height=400,
        margin=dict(l=20, r=20, t=60, b=20),
        template=config.PLOTLY_THEME,
        showlegend=True
    )
    
    return fig


def create_demographic_summary(input_data):
    """
    Create visual summary of demographic information
    
    Args:
        input_data: dict with demographic features
        
    Returns:
        plotly.graph_objects.Figure
    """
    demographics = {
        'Gender': input_data['gender'],
        'Age Group': input_data['age_desc'],
        'Jaundice': input_data['jaundice'],
        'Family History': input_data['austim'],
        'Previous Screening': input_data['used_app_before'],
        'Relation': input_data['relation']
    }
    
    # Create a table
    fig = go.Figure(data=[go.Table(
        header=dict(
            values=['<b>Demographic Factor</b>', '<b>Value</b>'],
            fill_color=config.COLOR_SCHEME["primary"],
            align='left',
            font=dict(color='white', size=14)
        ),
        cells=dict(
            values=[list(demographics.keys()), list(demographics.values())],
            fill_color='lavender',
            align='left',
            font=dict(size=12)
        )
    )])
    
    fig.update_layout(
        title="Demographic Information",
        height=300,
        margin=dict(l=20, r=20, t=60, b=20)
    )
    
    return fig


def create_comparison_radar(input_data, avg_scores=None):
    """
    Create radar chart comparing individual scores to average
    
    Args:
        input_data: dict with behavioral scores
        avg_scores: dict with average scores (optional)
        
    Returns:
        plotly.graph_objects.Figure
    """
    categories = [f"A{i}" for i in range(1, 11)]
    individual_scores = [input_data[f"A{i}_Score"] for i in range(1, 11)]
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=individual_scores,
        theta=categories,
        fill='toself',
        name='Individual Scores',
        line_color=config.COLOR_SCHEME["primary"]
    ))
    
    if avg_scores:
        avg_values = [avg_scores.get(f"A{i}_Score", 0.5) for i in range(1, 11)]
        fig.add_trace(go.Scatterpolar(
            r=avg_values,
            theta=categories,
            fill='toself',
            name='Average Scores',
            line_color=config.COLOR_SCHEME["secondary"],
            opacity=0.6
        ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1]
            )
        ),
        showlegend=True,
        title="Behavioral Assessment Radar",
        height=450,
        margin=dict(l=20, r=20, t=60, b=20),
        template=config.PLOTLY_THEME
    )
    
    return fig


# ═══════════════════════════════════════════════════════════════════════
# NEW: Model Comparison Dashboard Visualizations
# ═══════════════════════════════════════════════════════════════════════

def create_model_comparison_table(results):
    """
    Create an interactive table comparing all trained models.
    
    Args:
        results: list of dicts with Model, Accuracy, Precision, Recall, F1, ROC_AUC
        
    Returns:
        plotly.graph_objects.Figure
    """
    models = [r["Model"] for r in results]
    accuracy = [r["Accuracy"] for r in results]
    precision = [r["Precision"] for r in results]
    recall = [r["Recall"] for r in results]
    f1 = [r["F1"] for r in results]
    auc = [r["ROC_AUC"] for r in results]
    
    # Highlight best AUC row
    best_idx = int(np.argmax(auc))
    row_colors = []
    for i in range(len(models)):
        if i == best_idx:
            row_colors.append("#E8F5E9")  # light green for best
        else:
            row_colors.append("lavender")
    
    fig = go.Figure(data=[go.Table(
        header=dict(
            values=["<b>Model</b>", "<b>Accuracy</b>", "<b>Precision</b>",
                    "<b>Recall</b>", "<b>F1-Score</b>", "<b>ROC-AUC ✓</b>"],
            fill_color=config.COLOR_SCHEME["primary"],
            align="center",
            font=dict(color="white", size=14),
            height=35,
        ),
        cells=dict(
            values=[
                models,
                [f"{v:.4f}" for v in accuracy],
                [f"{v:.4f}" for v in precision],
                [f"{v:.4f}" for v in recall],
                [f"{v:.4f}" for v in f1],
                [f"{v:.4f}" for v in auc],
            ],
            fill_color=[row_colors] * 6,
            align="center",
            font=dict(size=13),
            height=30,
        ),
    )])
    
    fig.update_layout(
        title="Model Performance Comparison (best by AUC highlighted ✅)",
        height=280,
        margin=dict(l=20, r=20, t=50, b=10),
    )
    
    return fig


def create_model_metrics_bar(results):
    """
    Create grouped bar chart comparing model metrics side-by-side.
    
    Args:
        results: list of dicts from comparison results
        
    Returns:
        plotly.graph_objects.Figure
    """
    models = [r["Model"] for r in results]
    metrics = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
    colors = ["#4A90E2", "#50C878", "#F39C12", "#E74C3C", "#9B59B6"]
    
    fig = go.Figure()
    
    for metric, color in zip(metrics, colors):
        display_name = "ROC-AUC" if metric == "ROC_AUC" else metric
        fig.add_trace(go.Bar(
            name=display_name,
            x=models,
            y=[r[metric] for r in results],
            marker_color=color,
            text=[f"{r[metric]:.3f}" for r in results],
            textposition="auto",
        ))
    
    fig.update_layout(
        title="Model Metrics Comparison",
        barmode="group",
        xaxis_title="Classifier",
        yaxis_title="Score",
        yaxis=dict(range=[0, 1.05]),
        height=450,
        margin=dict(l=20, r=20, t=60, b=20),
        template=config.PLOTLY_THEME,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    
    return fig


def create_roc_curves_chart(results):
    """
    Create overlay ROC curves for all models.
    
    Args:
        results: list of dicts, each with 'fpr', 'tpr', 'Model', 'ROC_AUC'
        
    Returns:
        plotly.graph_objects.Figure
    """
    colors = ["#4A90E2", "#50C878", "#F39C12", "#E74C3C", "#9B59B6"]
    
    fig = go.Figure()
    
    for i, r in enumerate(results):
        fig.add_trace(go.Scatter(
            x=r["fpr"],
            y=r["tpr"],
            mode="lines",
            name=f'{r["Model"]} (AUC={r["ROC_AUC"]:.3f})',
            line=dict(color=colors[i % len(colors)], width=2),
        ))
    
    # Diagonal (random classifier)
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1],
        mode="lines",
        name="Random (AUC=0.500)",
        line=dict(color="grey", dash="dash", width=1),
    ))
    
    fig.update_layout(
        title="ROC Curves – All Classifiers",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        height=500,
        margin=dict(l=20, r=20, t=60, b=20),
        template=config.PLOTLY_THEME,
        legend=dict(x=0.55, y=0.05),
    )
    
    return fig


# ═══════════════════════════════════════════════════════════════════════
# NEW: SHAP Visualization
# ═══════════════════════════════════════════════════════════════════════

def create_shap_bar_chart(shap_values, feature_names, top_n=5):
    """
    Create a horizontal bar chart of per-prediction SHAP values (top N features).
    
    Args:
        shap_values: 1-D array of SHAP values for a single prediction
        feature_names: list of feature names matching shap_values
        top_n: number of top features to show
        
    Returns:
        plotly.graph_objects.Figure
    """
    abs_vals = np.abs(shap_values)
    top_idx = np.argsort(abs_vals)[-top_n:]  # ascending order
    
    feats = [feature_names[i] for i in top_idx]
    vals = [float(shap_values[i]) for i in top_idx]
    
    colors = [config.COLOR_SCHEME["danger"] if v > 0 else config.COLOR_SCHEME["success"]
              for v in vals]
    
    fig = go.Figure(go.Bar(
        x=vals,
        y=feats,
        orientation="h",
        marker=dict(color=colors),
        text=[f"{v:+.4f}" for v in vals],
        textposition="auto",
    ))
    
    fig.update_layout(
        title=f"Top-{top_n} SHAP Risk Factors for This Prediction",
        xaxis_title="SHAP Value (impact on risk prediction)",
        yaxis_title="Feature",
        height=350,
        margin=dict(l=20, r=20, t=60, b=20),
        template=config.PLOTLY_THEME,
        annotations=[
            dict(
                text="🔴 Red = increases risk  |  🟢 Green = decreases risk",
                xref="paper", yref="paper",
                x=0.5, y=-0.15, showarrow=False,
                font=dict(size=11, color="gray"),
            )
        ],
    )
    
    return fig


def create_shap_global_bar(top5_features):
    """
    Create global top-5 SHAP feature importance bar chart.
    
    Args:
        top5_features: list of (feature_name, mean_abs_shap) tuples
        
    Returns:
        plotly.graph_objects.Figure
    """
    names = [f[0] for f in top5_features][::-1]  # reverse for horizontal
    values = [f[1] for f in top5_features][::-1]
    
    fig = go.Figure(go.Bar(
        x=values,
        y=names,
        orientation="h",
        marker=dict(
            color=values,
            colorscale="Reds",
            showscale=True,
            colorbar=dict(title="Mean |SHAP|"),
        ),
        text=[f"{v:.4f}" for v in values],
        textposition="auto",
    ))
    
    fig.update_layout(
        title="Top-5 Global Risk Factors (SHAP KernelExplainer)",
        xaxis_title="Mean |SHAP Value|",
        yaxis_title="Feature",
        height=350,
        margin=dict(l=20, r=20, t=60, b=20),
        template=config.PLOTLY_THEME,
    )
    
    return fig
