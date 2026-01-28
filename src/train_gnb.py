import os
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.naive_bayes import GaussianNB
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
RESULTS_DIR = "results/nb"
os.makedirs(RESULTS_DIR, exist_ok=True)

# -------------------------
# Load preprocessed data
# -------------------------
X_train = np.load(os.path.join(DATA_DIR, "X_train_pca.npy"))
X_test = np.load(os.path.join(DATA_DIR, "X_test_pca.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"), allow_pickle=True)
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"), allow_pickle=True)

print("📂 Loaded PCA-preprocessed data for Naive Bayes")
print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# -------------------------
# Train Naive Bayes
# -------------------------
nb = GaussianNB()

print("🧠 Training Gaussian Naive Bayes...")
nb.fit(X_train, y_train)

joblib.dump(nb, os.path.join(MODELS_DIR, "nb_model.joblib"))
print("✔ Naive Bayes model saved")

# -------------------------
# Predictions
# -------------------------
y_train_pred = nb.predict(X_train)
y_test_pred = nb.predict(X_test)

# -------------------------
# Accuracy
# -------------------------
train_acc = accuracy_score(y_train, y_train_pred)
test_acc = accuracy_score(y_test, y_test_pred)

print("\n📊 ACCURACY (Naive Bayes)")
print(f"Training Accuracy : {train_acc * 100:.2f}%")
print(f"Testing Accuracy  : {test_acc * 100:.2f}%")

# Save accuracy
with open(os.path.join(RESULTS_DIR, "accuracy.txt"), "w") as f:
    f.write(f"Training Accuracy: {train_acc:.4f}\n")
    f.write(f"Testing Accuracy : {test_acc:.4f}\n")

# -------------------------
# Classification Report
# -------------------------
report = classification_report(y_test, y_test_pred, output_dict=True)
print("\nClassification Report (Test):")
print(classification_report(y_test, y_test_pred))

pd.DataFrame(report).transpose().to_csv(
    os.path.join(RESULTS_DIR, "classification_report.csv")
)

# -------------------------
# Confusion Matrix (PNG)
# -------------------------
cm = confusion_matrix(y_test, y_test_pred)

plt.figure(figsize=(7, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Naive Bayes – Confusion Matrix (Test)")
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

# GaussianNB supports predict_proba
y_prob = nb.predict_proba(X_test)

plt.figure(figsize=(7, 6))
for i, cls in enumerate(classes):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f"{cls} (AUC={roc_auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Naive Bayes – ROC Curve (Test)")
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
plt.title("Naive Bayes – Precision Recall Curve (Test)")
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "precision_recall_curve.png"), dpi=150)
plt.close()

print("\n✅ NAIVE BAYES TRAINING & EVALUATION COMPLETE")
print(f"📁 All NB metrics saved in: {RESULTS_DIR}")
