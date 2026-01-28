# generate_additional_research_materials.py
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, precision_recall_curve,
    classification_report
)
from sklearn.preprocessing import label_binarize

# -----------------------
# Paths / Config
# -----------------------
DATA_DIR = "data"
MODELS_DIR = "models"
RESULTS_DIR = "results"
TABLE_DIR = os.path.join(RESULTS_DIR, "tables")
HEATMAP_DIR = os.path.join(RESULTS_DIR, "heatmaps")
os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(HEATMAP_DIR, exist_ok=True)

# Uploaded file path (provided for tooling)
FILE_URL = "/mnt/data/822e0360-ae5c-4d12-b2e9-50dca41a667d.png"

# Files produced by your training pipeline
X_TEST_PATH = os.path.join(DATA_DIR, "X_test.csv")
Y_TEST_PATH = os.path.join(DATA_DIR, "y_test.csv")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.joblib")
PCA_PATH = os.path.join(MODELS_DIR, "pca.joblib")
MODEL_PATH = os.path.join(MODELS_DIR, "rf_model.joblib")

# -----------------------
# Load test data and model
# -----------------------
print("Loading test data and models...")
X_test = pd.read_csv(X_TEST_PATH)

# FIXED: squeeze is removed in new pandas
y_test = pd.read_csv(Y_TEST_PATH).iloc[:, 0]

scaler = joblib.load(SCALER_PATH)
pca = joblib.load(PCA_PATH)
model = joblib.load(MODEL_PATH)


# ensure numeric matrix
X_test_num = X_test.select_dtypes(include=[np.number]).copy()
# scale + pca
X_test_scaled = scaler.transform(X_test_num)
X_test_pca = pca.transform(X_test_scaled)

# predictions
y_pred = model.predict(X_test_pca)
if hasattr(model, "predict_proba"):
    y_prob = model.predict_proba(X_test_pca)
else:
    # fallback to one-hot approx
    classes = np.unique(y_test)
    y_prob = np.zeros((len(y_pred), len(classes)))
    for i, cls in enumerate(classes):
        y_prob[:, i] = (y_pred == cls).astype(float)

classes = np.unique(np.concatenate([y_test.astype(str).unique(), y_pred.astype(str).unique()]))

# -----------------------
# Confusion matrix & FP/FN analysis
# -----------------------
print("Computing confusion matrix and FP/FN statistics...")
cm = confusion_matrix(y_test, y_pred, labels=classes)
cm_df = pd.DataFrame(cm, index=classes, columns=classes)

# compute TP/FP/TN/FN per class
tp = np.diag(cm)
fn = cm.sum(axis=1) - tp
fp = cm.sum(axis=0) - tp
tn = cm.sum() - (tp + fp + fn)

stats = pd.DataFrame({
    "Class": classes,
    "TP": tp,
    "FP": fp,
    "TN": tn,
    "FN": fn,
})
stats["Support"] = stats["TP"] + stats["FN"]
stats["Precision"] = stats["TP"] / (stats["TP"] + stats["FP"]).replace(0, np.nan)
stats["Recall"] = stats["TP"] / (stats["TP"] + stats["FN"]).replace(0, np.nan)
stats["FPR"] = stats["FP"] / (stats["FP"] + stats["TN"]).replace(0, np.nan)
stats["FNR"] = stats["FN"] / (stats["FN"] + stats["TP"]).replace(0, np.nan)
stats = stats.fillna(0)
stats.set_index("Class", inplace=True)

# save table CSV
stats_csv = os.path.join(TABLE_DIR, "per_class_fp_fn_stats.csv")
stats.to_csv(stats_csv)
print("Saved per-class FP/FN stats:", stats_csv)

# pretty PNG (table-like heatmap)
plt.figure(figsize=(10, max(4, len(classes)*0.3)))
sns.heatmap(stats[["TP","FP","FN","TN"]], annot=True, fmt="d", cmap="Blues")
plt.title("Per-class TP / FP / FN / TN")
plt.tight_layout()
plt.savefig(os.path.join(HEATMAP_DIR, "per_class_tp_fp_fn_heatmap.png"), dpi=200)
plt.close()

# Save FPR and FNR heatmap
plt.figure(figsize=(10, max(3, len(classes)*0.25)))
sns.heatmap(stats[["FPR","FNR"]], annot=True, fmt=".4f", cmap="Reds")
plt.title("Per-class FPR / FNR")
plt.tight_layout()
plt.savefig(os.path.join(HEATMAP_DIR, "per_class_fpr_fnr.png"), dpi=200)
plt.close()

# -----------------------
# Class imbalance analysis & suggestions
# -----------------------
print("Analyzing class imbalance...")
class_counts = pd.Series(y_test).value_counts().reindex(classes).fillna(0).astype(int)
class_pct = (class_counts / class_counts.sum() * 100).round(4)

imbalance_df = pd.DataFrame({
    "Class": classes,
    "Count": class_counts.values,
    "Percentage": class_pct.values
}).set_index("Class")

imbalance_csv = os.path.join(TABLE_DIR, "class_imbalance.csv")
imbalance_df.to_csv(imbalance_csv)
print("Saved class imbalance CSV:", imbalance_csv)

# Plot bar chart for class counts
plt.figure(figsize=(12,4))
sns.barplot(x=imbalance_df.index, y="Count", data=imbalance_df.reset_index())
plt.xticks(rotation=45, ha='right')
plt.title("Class distribution (Test set)")
plt.tight_layout()
plt.savefig(os.path.join(HEATMAP_DIR, "class_distribution_bar.png"), dpi=200)
plt.close()

# Suggest simple remedies csv
suggestions = []
total = class_counts.sum()
for c, cnt in class_counts.items():
    if cnt == 0:
        suggestions.append((c, cnt, "No samples - cannot train; remove or gather data"))
    elif cnt < 500:
        suggestions.append((c, cnt, "Very few samples - consider oversampling (SMOTE) or data augmentation"))
    elif cnt < total * 0.01:
        suggestions.append((c, cnt, "Low frequency - consider class weighting or targeted oversampling"))
    else:
        suggestions.append((c, cnt, "OK"))

suggest_df = pd.DataFrame(suggestions, columns=["Class", "Count", "Suggested Action"]).set_index("Class")
suggest_csv = os.path.join(TABLE_DIR, "imbalance_suggestions.csv")
suggest_df.to_csv(suggest_csv)
print("Saved imbalance suggestions:", suggest_csv)

# -----------------------
# ROC AUC per attack type (and plot)
# -----------------------
print("Computing ROC AUC per class and plotting ROC curves...")
# Binarize labels for multiclass ROC
classes_list = list(classes)
y_test_bin = label_binarize(y_test, classes=classes_list)
if y_test_bin.shape[1] != y_prob.shape[1]:
    # try to reorder/provide consistent columns for y_prob
    # attempt to build y_prob columns aligned with classes_list if model.classes_ exists
    if hasattr(model, "classes_"):
        model_classes = list(model.classes_)
        # build full prob matrix
        prob_full = np.zeros((len(y_prob), len(classes_list)))
        for i, cls in enumerate(classes_list):
            if cls in model_classes:
                prob_full[:, i] = y_prob[:, model_classes.index(cls)]
            else:
                prob_full[:, i] = 0.0
        y_prob = prob_full
    else:
        # fallback: pad or trim
        if y_prob.shape[1] < len(classes_list):
            # pad zeros
            pad = np.zeros((len(y_prob), len(classes_list) - y_prob.shape[1]))
            y_prob = np.hstack([y_prob, pad])
        else:
            y_prob = y_prob[:, :len(classes_list)]

auc_list = []
plt.figure(figsize=(10, 8))
for i, cls in enumerate(classes_list):
    try:
        fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
    except Exception:
        fpr = tpr = np.array([0,1])
        roc_auc = np.nan
    auc_list.append((cls, roc_auc))
    plt.plot(fpr, tpr, lw=2, label=f"{cls} (AUC = {np.round(roc_auc,3) if not np.isnan(roc_auc) else 'nan'})")

plt.plot([0,1],[0,1],"k--", lw=1)
plt.legend(loc="lower right", fontsize="small")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves per Class")
plt.tight_layout()
roc_png = os.path.join(HEATMAP_DIR, "roc_curves_per_class.png")
plt.savefig(roc_png, dpi=200)
plt.close()

# Save AUC table
auc_df = pd.DataFrame(auc_list, columns=["Class","AUC"]).set_index("Class").sort_values("AUC", ascending=False)
auc_csv = os.path.join(TABLE_DIR, "auc_per_class.csv")
auc_df.to_csv(auc_csv)
print("Saved AUC per class CSV:", auc_csv)

# AUC bar chart
plt.figure(figsize=(10,4))
sns.barplot(x=auc_df.index, y="AUC", data=auc_df.reset_index())
plt.xticks(rotation=45, ha='right')
plt.title("AUC per Class")
plt.tight_layout()
plt.savefig(os.path.join(HEATMAP_DIR, "auc_per_class_bar.png"), dpi=200)
plt.close()

# -----------------------
# Save a concise summary CSV (for paper)
# -----------------------
summary = pd.concat([
    stats[["TP","FP","FN","TN","Precision","Recall","FPR","FNR"]],
    imbalance_df,
    auc_df
], axis=1, sort=False)

summary.to_csv(os.path.join(TABLE_DIR, "summary_per_class_for_paper.csv"))
print("Saved final summary CSV for paper:", os.path.join(TABLE_DIR, "summary_per_class_for_paper.csv"))

print("\nAll additional research materials generated.")
print("Tables:", TABLE_DIR)
print("Heatmaps:", HEATMAP_DIR)
print("Uploaded file path (for tooling):", FILE_URL)
