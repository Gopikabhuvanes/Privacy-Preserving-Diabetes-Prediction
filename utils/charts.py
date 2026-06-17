"""
Clean Charts for DP-ML Dashboard - Fixed Version
"""

import numpy as np
import plotly.graph_objects as go

PALETTE = {
    "accent1": "#00d4ff",
    "accent2": "#7c3aed",
    "accent3": "#10b981",
    "accent4": "#f59e0b",
    "danger": "#ef4444",
    "text": "#e6edf3",
}

LAYOUT_BASE = dict(
    paper_bgcolor="#161b22",
    plot_bgcolor="#161b22",
    font=dict(color=PALETTE["text"], family="'Space Mono', monospace"),
    margin=dict(l=60, r=30, t=70, b=60),
    height=380,
)

def _fig_json(fig):
    return fig.to_json()

# 1. Accuracy vs ε (Main Chart you requested)
def accuracy_vs_epsilon_chart(results):
    eps = [r["epsilon"] for r in results]
    acc = [r["accuracy"] for r in results]
    auc = [r.get("auc_roc", 50) for r in results]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=eps, y=acc, mode="lines+markers",
        name="Accuracy (%)",
        line=dict(color=PALETTE["accent1"], width=3),
        marker=dict(size=10)
    ))

    fig.add_trace(go.Scatter(
        x=eps, y=auc, mode="lines+markers",
        name="AUC-ROC (%)",
        line=dict(color=PALETTE["accent3"], width=3, dash="dash"),
        marker=dict(size=10)
    ))

    fig.update_layout(
        **LAYOUT_BASE,
        title="Accuracy vs ε (Privacy vs Utility Trade-off)",
        xaxis=dict(title="Privacy Budget (ε)", type="log"),
        yaxis=dict(title="Performance (%)", range=[40, 100]),
    )
    return _fig_json(fig)

# 2. Training Loss Curves
def loss_curves_chart(results):
    colors = [PALETTE["accent1"], PALETTE["accent3"], PALETTE["accent4"], PALETTE["danger"]]
    fig = go.Figure()

    for i, r in enumerate(results):
        losses = r.get("loss_history", [])
        if not losses:
            continue
        fig.add_trace(go.Scatter(
            x=list(range(1, len(losses) + 1)),
            y=losses,
            mode="lines",
            name=f"ε={r['epsilon']}",
            line=dict(color=colors[i % len(colors)], width=3),
        ))

    fig.update_layout(
        **LAYOUT_BASE,
        title="Training Loss Curves",
        xaxis=dict(title="Epoch"),
        yaxis=dict(title="Binary Cross Entropy Loss"),
    )
    return _fig_json(fig)

# 3. Noise Distribution (Safe fillcolor)
def noise_distribution_chart(epsilon_values, mechanism="gaussian"):
    colors = [PALETTE["accent1"], PALETTE["accent3"], PALETTE["accent4"], PALETTE["danger"]]
    fig = go.Figure()
    x = np.linspace(-10, 10, 1000)

    for i, eps in enumerate(epsilon_values):
        eps = max(eps, 0.01)
        if mechanism.lower() == "laplace":
            scale = 1.0 / eps
            y = (1 / (2 * scale)) * np.exp(-np.abs(x) / scale)
        else:
            sigma = np.sqrt(2 * np.log(1.25 / 1e-5)) / eps
            y = (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * (x / sigma)**2)

        fig.add_trace(go.Scatter(
            x=x, y=y,
            mode="lines",
            name=f"ε={eps}",
            line=dict(color=colors[i % len(colors)], width=2.8),
            fill="tozeroy",
            fillcolor=colors[i % len(colors)] + "22",   # Safe alpha
        ))

    fig.update_layout(
        **LAYOUT_BASE,
        title=f"{mechanism.capitalize()} Noise Distribution",
        xaxis=dict(title="Noise Value"),
        yaxis=dict(title="Probability Density"),
    )
    return _fig_json(fig)

# 4. Radar Chart (Fixed - no invalid fillcolor)
def metrics_radar_chart(results):
    categories = ["Accuracy", "AUC-ROC", "Precision", "Recall", "F1-Score"]
    colors = [PALETTE["accent1"], PALETTE["accent3"], PALETTE["accent4"], PALETTE["danger"]]

    fig = go.Figure()

    for i, r in enumerate(results):
        values = [
            r.get("accuracy", 50),
            r.get("auc_roc", 50),
            r.get("precision", 50),
            r.get("recall", 50),
            r.get("f1_score", 50),
        ]
        fig.add_trace(go.Scatterpolar(
            r=values + [values[0]],
            theta=categories + [categories[0]],
            fill="toself",
            line=dict(color=colors[i % len(colors)], width=2.5),
            name=f"ε={r.get('epsilon', '?')}",
        ))

    fig.update_layout(
        **LAYOUT_BASE,
        title="Multi-Metric Radar Chart",
        polar=dict(radialaxis=dict(range=[40, 100])),
        height=400,
    )
    return _fig_json(fig)

# 5. Feature Importance
def feature_importance_chart(weights, feature_names, epsilon):
    importance = np.abs(np.array(weights))
    order = np.argsort(importance)[::-1]

    fig = go.Figure(go.Bar(
        x=importance[order],
        y=[feature_names[i] for i in order],
        orientation="h",
        marker=dict(color=importance[order], colorscale="Viridis"),
    ))

    fig.update_layout(
        **LAYOUT_BASE,
        title=f"Feature Importance at ε={epsilon}",
        xaxis=dict(title="|Weight Magnitude|"),
        yaxis=dict(autorange="reversed"),
    )
    return _fig_json(fig)