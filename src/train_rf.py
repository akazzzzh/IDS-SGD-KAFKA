import os
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve
)
from sklearn.preprocessing import label_binarize

# -------------------------
# Config
# -------------------------
DATA_DIR = "data"
MODELS_DIR = "models"
RESULTS_DIR = "results/rf"
os.makedirs(RESULTS_DIR, exist_ok=True)

# -------------------------
# Load preprocessed data
# -------------------------
X_train = np.load(os.path.join(DATA_DIR, "X_train_pca.npy"))
X_test = np.load(os.path.join(DATA_DIR, "X_test_pca.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"), allow_pickle=True)
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"), allow_pickle=True)


print("📂 Loaded preprocessed PCA data")
print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# -------------------------
# Train Random Forest
# -------------------------
rf = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

print("🌲 Training Random Forest...")
rf.fit(X_train, y_train)

joblib.dump(rf, os.path.join(MODELS_DIR, "rf_model.joblib"))
print("✔ Random Forest model saved")

# -------------------------
# Predictions
# -------------------------
y_train_pred = rf.predict(X_train)
y_test_pred = rf.predict(X_test)

# -------------------------
# Accuracy
# -------------------------
train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print("\n📊 ACCURACY")
print(f"Training Accuracy : {train_acc * 100:.2f}%")
print(f"Testing Accuracy  : {test_acc * 100:.2f}%")

# Save accuracy for comparison tables
with open(os.path.join(RESULTS_DIR, "accuracy.txt"), "w") as f:
    f.write(f"Training Accuracy: {train_acc:.4f}\n")
    f.write(f"Testing Accuracy : {test_acc:.4f}\n")

# -------------------------
# Classification Report
# -------------------------
report = classification_report(y_test, y_test_pred, output_dict=True)
print("\nClassification Report (Test):")
print(classification_report(y_test, y_test_pred))

# Save classification report
import pandas as pd
pd.DataFrame(report).transpose().to_csv(
    os.path.join(RESULTS_DIR, "classification_report.csv")
)

# -------------------------
# Confusion Matrix (PNG)
# -------------------------
cm = confusion_matrix(y_test, y_test_pred)
plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Random Forest – Confusion Matrix (Test)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrix.png"), dpi=150)
plt.close()

# -------------------------
# ROC Curve (Multiclass)
# -------------------------
classes = np.unique(y_test)
y_test_bin = label_binarize(y_test, classes=classes)
y_prob = rf.predict_proba(X_test)

plt.figure(figsize=(7, 6))
for i, cls in enumerate(classes):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f"{cls} (AUC={roc_auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Random Forest – ROC Curve (Test)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "roc_curve.png"), dpi=150)
plt.close()

# -------------------------
# Precision–Recall Curve
# -------------------------
plt.figure(figsize=(7, 6))
for i, cls in enumerate(classes):
    precision, recall, _ = precision_recall_curve(
        y_test_bin[:, i], y_prob[:, i]
    )
    plt.plot(recall, precision, lw=2, label=str(cls))

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Random Forest – Precision Recall Curve (Test)")
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "precision_recall_curve.png"), dpi=150)
plt.close()

# -------------------------
# Feature Importance (PCA components)
# -------------------------
importances = rf.feature_importances_
top_k = min(20, len(importances))
top_idx = np.argsort(importances)[-top_k:]

plt.figure(figsize=(7, 6))
plt.barh(range(top_k), importances[top_idx])
plt.yticks(range(top_k), [f"PC{i+1}" for i in top_idx])
plt.xlabel("Importance")
plt.title(f"Top {top_k} Feature Importances (PCA Components)")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "feature_importance.png"), dpi=150)
plt.close()

print("\n✅ RANDOM FOREST TRAINING & EVALUATION COMPLETE")
print(f"📁 All RF metrics saved in: {RESULTS_DIR}")
