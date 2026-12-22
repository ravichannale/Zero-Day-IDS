"""
Visualization Module (Report Section 1.6.4).

Generates high-resolution Matplotlib/Seaborn output charts saved in `outputs/plots/`:
  1. 01_model_comparison.png        - Overall, Known, Zero-Day Recall & FPR comparison
  2. 02_confusion_matrices.png      - Side-by-side confusion matrices (RF, XGBoost, Hybrid)
  3. 03_roc_curves.png              - ROC curves for all models + Hybrid System
  4. 04_autoencoder_reconstruction.png - Reconstruction error distribution (Benign vs Known vs Zero-Day)
  5. 05_zeroday_detection.png       - Per-attack-family recall (including unseen Zero-Day families!)
  6. 06_feature_importance.png      - Top network flow features (XGBoost / Random Forest)
  7. 07_severity_response_summary.png - Alert severity, threat source & automated response breakdown
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, roc_curve

sns.set_theme(style="whitegrid", font_scale=1.0)

PALETTE = {
    "primary": "#1D4ED8",
    "teal": "#0D9488",
    "amber": "#D97706",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "slate": "#475569",
    "green": "#16A34A",
}


def generate_all_plots(
    plots_dir: Path,
    model_metrics: dict,
    roc_data: dict,
    y_test_binary: np.ndarray,
    preds_map: dict[str, np.ndarray],
    ae_errors: np.ndarray,
    ae_threshold: float,
    test_labels: np.ndarray,
    per_class_recall: dict[str, dict[str, float]],
    feature_names: list[str],
    feature_importances: np.ndarray,
    response_summary: dict,
) -> list[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # 1. Model Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(11, 5.5), dpi=160)
    models = list(model_metrics.keys())
    x = np.arange(len(models))
    width = 0.20

    known_rec = [model_metrics[m]["known_attack_recall"] * 100 for m in models]
    zd_rec = [model_metrics[m]["zeroday_recall"] * 100 for m in models]
    overall_f1 = [model_metrics[m]["f1_score"] * 100 for m in models]
    fpr = [model_metrics[m]["false_positive_rate"] * 100 for m in models]

    b1 = ax.bar(x - 1.5 * width, known_rec, width, label="Known Attack Recall (%)", color=PALETTE["primary"])
    b2 = ax.bar(x - 0.5 * width, zd_rec, width, label="Zero-Day Recall (%)", color=PALETTE["red"])
    b3 = ax.bar(x + 0.5 * width, overall_f1, width, label="Overall F1 Score (%)", color=PALETTE["teal"])
    b4 = ax.bar(x + 1.5 * width, fpr, width, label="False Positive Rate (%)", color=PALETTE["amber"])

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=7.5, xytext=(0, 2), textcoords="offset points")

    ax.set_xticks(x)
    ax.set_xticklabels(models, fontweight="bold")
    ax.set_ylim(0, 114)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Model Performance Comparison: Known vs. Unseen Zero-Day Cyberattacks", fontweight="bold", pad=12)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=4, frameon=False)
    fig.tight_layout()
    p1 = plots_dir / "01_model_comparison.png"
    fig.savefig(p1, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1.name)

    # 2. Confusion Matrices (RandomForest, XGBoost, HybridSystem)
    cm_models = [m for m in ["RandomForest", "XGBoost", "HybridSystem"] if m in preds_map]
    fig, axes = plt.subplots(1, len(cm_models), figsize=(4.8 * len(cm_models), 4.2), dpi=160)
    if len(cm_models) == 1:
        axes = [axes]
    for ax, name in zip(axes, cm_models):
        cm = confusion_matrix(y_test_binary, preds_map[name])
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            xticklabels=["Normal", "Attack"], yticklabels=["Normal", "Attack"],
            annot_kws={"size": 12, "weight": "bold"},
        )
        ax.set_title(f"{name}\n(Test: Benign + Known + Zero-Day)", fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.tight_layout()
    p2 = plots_dir / "02_confusion_matrices.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2.name)

    # 3. ROC Curves
    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=160)
    colors = [PALETTE["slate"], PALETTE["purple"], PALETTE["primary"], PALETTE["amber"], PALETTE["teal"], PALETTE["red"]]
    for (name, scores), color in zip(roc_data.items(), colors):
        fpr_c, tpr_c, _ = roc_curve(y_test_binary, scores)
        score_auc = auc(fpr_c, tpr_c)
        lw = 2.8 if name == "HybridSystem" else 1.8
        ls = "-" if name in ("HybridSystem", "XGBoost", "RandomForest") else "--"
        ax.plot(fpr_c, tpr_c, label=f"{name} (AUC = {score_auc:.3f})", color=color, linewidth=lw, linestyle=ls)
    ax.plot([0, 1], [0, 1], "k:", linewidth=1.2, label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves on Combined Test Set (Incl. Unseen Zero-Day Attacks)", fontweight="bold", pad=10)
    ax.legend(loc="lower right", frameon=True)
    fig.tight_layout()
    p3 = plots_dir / "03_roc_curves.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)
    saved.append(p3.name)

    # 4. Autoencoder Reconstruction Error Distribution (log scale clipped for readability)
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=160)
    is_benign = test_labels == "BENIGN"
    is_zd = np.array([str(lbl).startswith("ZeroDay_") for lbl in test_labels])
    is_known = (~is_benign) & (~is_zd)

    cap = np.quantile(ae_errors, 0.99)
    log_ben = np.log10(np.clip(ae_errors[is_benign], 1e-4, cap * 1.5))
    log_knw = np.log10(np.clip(ae_errors[is_known], 1e-4, cap * 1.5))
    log_zd = np.log10(np.clip(ae_errors[is_zd], 1e-4, cap * 1.5))

    ax.hist(log_ben, bins=45, alpha=0.55, density=True, label="Benign Traffic", color=PALETTE["green"])
    ax.hist(log_knw, bins=45, alpha=0.50, density=True, label="Known Attacks", color=PALETTE["primary"])
    ax.hist(log_zd, bins=45, alpha=0.60, density=True, label="Unseen Zero-Day Attacks", color=PALETTE["red"])
    ax.axvline(np.log10(max(ae_threshold, 1e-4)), color="black", linestyle="--", linewidth=2.0,
               label=f"Threshold = {ae_threshold:.2f} (96th pct benign)")
    ax.set_xlabel("log10(Autoencoder Reconstruction MSE)")
    ax.set_ylabel("Density")
    ax.set_title("Neural Autoencoder Reconstruction Error Distribution", fontweight="bold", pad=10)
    ax.legend(frameon=True)
    fig.tight_layout()
    p4 = plots_dir / "04_autoencoder_reconstruction.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)
    saved.append(p4.name)

    # 5. Per-Attack-Family Recall (Highlight Zero-Day Advantage!)
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    classes = list(next(iter(per_class_recall.values())).keys())
    selected = [m for m in ["XGBoost", "IsolationForest", "Autoencoder", "HybridSystem"] if m in per_class_recall]
    x = np.arange(len(classes))
    w = 0.20
    m_colors = {
        "XGBoost": PALETTE["primary"],
        "IsolationForest": PALETTE["purple"],
        "Autoencoder": PALETTE["amber"],
        "HybridSystem": PALETTE["red"],
    }
    for idx, m in enumerate(selected):
        vals = [per_class_recall[m][c] * 100 for c in classes]
        offset = (idx - (len(selected) - 1) / 2) * w
        bars = ax.bar(x + offset, vals, w, label=m, color=m_colors.get(m, PALETTE["teal"]))
        for b in bars:
            h = b.get_height()
            ax.annotate(f"{h:.0f}", (b.get_x() + b.get_width() / 2, h),
                        ha="center", va="bottom", fontsize=7.5, xytext=(0, 2), textcoords="offset points")

    # Visual separator between Known Attacks and Zero-Day Attacks
    first_zd = next((i for i, c in enumerate(classes) if c.startswith("ZeroDay_")), None)
    if first_zd is not None:
        ax.axvline(first_zd - 0.5, color="#334155", linestyle="--", linewidth=1.6)
        ax.text(first_zd - 0.42, 108, "Unseen Zero-Day Attacks →", fontsize=9, fontweight="bold", color=PALETTE["red"])

    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=15, ha="right", fontweight="bold")
    ax.set_ylim(0, 118)
    ax.set_ylabel("Detection Rate / Recall (%)")
    ax.set_title("Per-Attack Detection Rate: Supervised vs. Anomaly vs. Hybrid System", fontweight="bold", pad=10)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=False)
    fig.tight_layout()
    p5 = plots_dir / "05_zeroday_detection.png"
    fig.savefig(p5, bbox_inches="tight")
    plt.close(fig)
    saved.append(p5.name)

    # 6. Feature Importance (Top 12)
    top_idx = np.argsort(feature_importances)[-12:]
    fig, ax = plt.subplots(figsize=(8.8, 5.2), dpi=160)
    ax.barh([feature_names[i] for i in top_idx], feature_importances[top_idx], color=PALETTE["teal"])
    ax.set_xlabel("Relative Importance Score")
    ax.set_title("Top 12 Network Flow Features for Attack Classification (XGBoost)", fontweight="bold", pad=10)
    fig.tight_layout()
    p6 = plots_dir / "06_feature_importance.png"
    fig.savefig(p6, bbox_inches="tight")
    plt.close(fig)
    saved.append(p6.name)

    # 7. Automated Response & Severity Breakdown
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.4), dpi=160)
    sev_counts = response_summary.get("severity_counts", {})
    sev_order = [k for k in ["MEDIUM", "HIGH", "CRITICAL"] if k in sev_counts]
    sev_colors = [PALETTE["amber"] if k == "MEDIUM" else PALETTE["red"] if k == "CRITICAL" else "#F97316" for k in sev_order]
    axes[0].bar(sev_order, [sev_counts[k] for k in sev_order], color=sev_colors)
    axes[0].set_title("Alert Severity Distribution", fontweight="bold")
    axes[0].set_ylabel("Number of Alerts")

    src_counts = response_summary.get("source_counts", {})
    axes[1].pie(
        list(src_counts.values()),
        labels=list(src_counts.keys()),
        autopct="%1.1f%%",
        startangle=135,
        colors=[PALETTE["primary"], PALETTE["red"], PALETTE["teal"], PALETTE["amber"]],
        textprops={"fontsize": 8.5},
    )
    axes[1].set_title("Detection Source Attribution", fontweight="bold")

    act_counts = response_summary.get("action_counts", {})
    act_labels = [k.replace("_", "\n") for k in act_counts.keys()]
    axes[2].bar(act_labels, list(act_counts.values()), color=[PALETTE["red"], PALETTE["amber"], PALETTE["purple"]])
    axes[2].set_title("Automated Response Actions", fontweight="bold")
    axes[2].set_ylabel("Count")
    axes[2].tick_params(axis="x", labelsize=8)

    fig.suptitle("Automated Threat Response & Incident Summary (Test Replay)", fontweight="bold", y=1.02)
    fig.tight_layout()
    p7 = plots_dir / "07_severity_response_summary.png"
    fig.savefig(p7, bbox_inches="tight")
    plt.close(fig)
    saved.append(p7.name)

    return saved
