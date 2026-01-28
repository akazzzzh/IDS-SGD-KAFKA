import os
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve
)
from sklearn.preprocessing import LabelEncoder, label_binarize

# -------------------------
# Config
# -------------------------
DATA_DIR = "data"
MODELS_DIR = "models"
RESULTS_DIR = "results/sgd"
os.makedirs(RESULTS_DIR, exist_ok=True)

# -------------------------
# Load preprocessed data
# -------------------------
X_train = np.load(os.path.join(DATA_DIR, "X_train_pca.npy"))
X_test = np.load(os.path.join(DATA_DIR, "X_test_pca.npy"))
y_train = np.load(os.path.join(DATA_DIR, "y_train.npy"), allow_pickle=True)
y_test = np.load(os.path.join(DATA_DIR, "y_test.npy"), allow_pickle=True)

print("📂 Loaded PCA-preprocessed data for SGDClassifier")
print(f"Train shape: {X_train.shape}, Test shape: {X_test.shape}")

# -------------------------
# Encode labels
# -------------------------
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)

joblib.dump(le, os.path.join(MODELS_DIR, "sgd_label_encoder.joblib"))

num_classes = len(np.unique(y_train_enc))
print(f"✔ Number of classes: {num_classes}")

# -------------------------
# Train SGDClassifier (LOGISTIC LOSS)
# -------------------------
sgd = SGDClassifier(
    loss="log_loss",      # logistic regression
    max_iter=1000,
    tol=1e-3,
    learning_rate="optimal",
    n_jobs=-1,
    random_state=42
)

print("⚡ Training SGDClassifier (very fast)...")
sgd.fit(X_train, y_train_enc)

joblib.dump(sgd, os.path.join(MODELS_DIR, "sgd_model.joblib"))
print("✔ SGD model saved")

# -------------------------
# Predictions
# -------------------------
y_train_pred = sgd.predict(X_train)
y_test_pred = sgd.predict(X_test)

# -------------------------
# Accuracy
# -------------------------
train_acc = accuracy_score(y_train_enc, y_train_pred)
test_acc = accuracy_score(y_test_enc, y_test_pred)

print("\n📊 ACCURACY (SGDClassifier)")
print(f"Training Accuracy : {train_acc * 100:.2f}%")
print(f"Testing Accuracy  : {test_acc * 100:.2f}%")

with open(os.path.join(RESULTS_DIR, "accuracy.txt"), "w") as f:
    f.write(f"Training Accuracy: {train_acc:.4f}\n")
    f.write(f"Testing Accuracy : {test_acc:.4f}\n")

# -------------------------
# Classification Report
# -------------------------
report = classification_report(
    y_test_enc,
    y_test_pred,
    target_names=le.classes_,
    output_dict=True
)

print("\nClassification Report (Test):")
print(classification_report(y_test_enc, y_test_pred, target_names=le.classes_))

pd.DataFrame(report).transpose().to_csv(
    os.path.join(RESULTS_DIR, "classification_report.csv")
)

# -------------------------
# Confusion Matrix
# -------------------------
# -------------------------
# Confusion Matrix (Clean – No Bottom Labels)
# -------------------------
cm = confusion_matrix(y_test_enc, y_test_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    yticklabels=le.classes_,   # keep LEFT labels
    xticklabels=False         # remove BOTTOM labels
)

plt.title("SGDClassifier – Confusion Matrix (Test)")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.savefig(
    os.path.join(RESULTS_DIR, "confusion_matrix_clean.png"),
    dpi=150
)
plt.close()


# -------------------------
# Precision–Recall Curve (Legend Outside)
# -------------------------
plt.figure(figsize=(10, 6))  # wider figure = space for legend

for i, cls in enumerate(le.classes_):
    precision, recall, _ = precision_recall_curve(
        y_test_bin[:, i], y_prob[:, i]
    )
    plt.plot(recall, precision, lw=2, label=cls)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("SGDClassifier – Precision Recall Curve (Test)")

# 👉 Push plot left, reserve space on right
plt.subplots_adjust(right=0.72)

# 👉 Legend OUTSIDE the plot
plt.legend(
    loc="center left",
    bbox_to_anchor=(1.02, 0.5),
    fontsize=9,
    frameon=True
)

plt.tight_layout()
plt.savefig(
    os.path.join(RESULTS_DIR, "precision_recall_curve_outside_legend.png"),
    dpi=150,
    bbox_inches="tight"
)
plt.close()


# -------------------------
# ROC Curve (using predict_proba)
# -------------------------
y_prob = sgd.predict_proba(X_test)
y_test_bin = label_binarize(y_test_enc, classes=range(num_classes))

plt.figure(figsize=(7, 6))
for i, cls in enumerate(le.classes_):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, lw=2, label=f"{cls} (AUC={roc_auc:.3f})")

plt.plot([0, 1], [0, 1], "k--", lw=1)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("SGDClassifier – ROC Curve (Test)")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "roc_curve.png"), dpi=150)
plt.close()

# -------------------------
# Precision–Recall Curve
# -------------------------
plt.figure(figsize=(7, 6))
for i, cls in enumerate(le.classes_):
    precision, recall, _ = precision_recall_curve(
        y_test_bin[:, i], y_prob[:, i]
    )
    plt.plot(recall, precision, lw=2, label=cls)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("SGDClassifier – Precision Recall Curve (Test)")
plt.legend(loc="lower left")
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, "precision_recall_curve.png"), dpi=150)
plt.close()

print("\n✅ SGDClassifier TRAINING & EVALUATION COMPLETE")
print(f"📁 All SGD metrics saved in: {RESULTS_DIR}")
