import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "cleaned_data.csv"
MODEL_PATH = ROOT / "models"
REPORT_PATH = ROOT / "reports"

REPORT_PATH.mkdir(exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

TARGET = "SeriousDlqin2yrs"
X = df.drop(columns=[TARGET])
y = df[TARGET]

# Recreate the same test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Load trained models
models = {
    "Logistic Regression": joblib.load(
        MODEL_PATH / "logistic_regression.pkl"
    ),
    "Random Forest": joblib.load(
        MODEL_PATH / "random_forest.pkl"
    )
}

# Store model probabilities
probabilities = {}

for name, model in models.items():
    probabilities[name] = model.predict_proba(X_test)[:, 1]

# 1. Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, (name, model) in zip(axes, models.items()):
    predictions = model.predict(X_test)

    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(name)

plt.tight_layout()
plt.savefig(REPORT_PATH / "confusion_matrices.png", dpi=300)
plt.close()

# 2. ROC curve
plt.figure(figsize=(8, 6))

for name, probs in probabilities.items():
    fpr, tpr, _ = roc_curve(y_test, probs)
    auc = roc_auc_score(y_test, probs)

    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(REPORT_PATH / "roc_curve.png", dpi=300)
plt.close()

# 3. Precision-Recall curve
plt.figure(figsize=(8, 6))

for name, probs in probabilities.items():
    precision, recall, _ = precision_recall_curve(y_test, probs)
    ap = average_precision_score(y_test, probs)

    plt.plot(recall, precision, label=f"{name} (AP = {ap:.3f})")

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(REPORT_PATH / "precision_recall_curve.png", dpi=300)
plt.close()

# 4. Random Forest feature importance
rf_model = models["Random Forest"]
rf_classifier = rf_model.named_steps["model"]

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_classifier.feature_importances_
}).sort_values(by="Importance", ascending=False)

feature_importance.to_csv(
    REPORT_PATH / "feature_importance.csv",
    index=False
)

plt.figure(figsize=(10, 6))
plt.barh(
    feature_importance["Feature"][::-1],
    feature_importance["Importance"][::-1]
)
plt.xlabel("Importance")
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.savefig(REPORT_PATH / "feature_importance.png", dpi=300)
plt.close()

# 5. Threshold analysis for Random Forest
rf_probs = probabilities["Random Forest"]

threshold_results = []

for threshold in np.arange(0.10, 0.91, 0.05):
    predictions = (rf_probs >= threshold).astype(int)

    threshold_results.append({
        "Threshold": round(threshold, 2),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        )
    })

threshold_df = pd.DataFrame(threshold_results)

threshold_df.to_csv(
    REPORT_PATH / "threshold_analysis.csv",
    index=False
)

# Threshold analysis chart
plt.figure(figsize=(9, 6))

plt.plot(
    threshold_df["Threshold"],
    threshold_df["Precision"],
    marker="o",
    label="Precision"
)

plt.plot(
    threshold_df["Threshold"],
    threshold_df["Recall"],
    marker="o",
    label="Recall"
)

plt.plot(
    threshold_df["Threshold"],
    threshold_df["F1 Score"],
    marker="o",
    label="F1 Score"
)

plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.title("Random Forest Threshold Analysis")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(REPORT_PATH / "threshold_analysis.png", dpi=300)
plt.close()

print("\n========== MODEL EVALUATION COMPLETED ==========")

print("\nRandom Forest Feature Importance:")
print(feature_importance.to_string(index=False))

print("\nThreshold Analysis:")
print(threshold_df.to_string(index=False))

print("\nEvaluation reports saved in:")
print(REPORT_PATH)
