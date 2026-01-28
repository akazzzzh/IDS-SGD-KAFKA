import os
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# -------------------------
# Config
# -------------------------
DATA_PATH = "data/cicids_bruteforce_plus_dos_merged_safe.csv"
DATA_DIR = "data"
MODELS_DIR = "models"
RESULTS_DIR = "results"

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# -------------------------
# Load dataset
# -------------------------
print("📂 Loading dataset...")
df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape}")

# Drop timestamp if present
if "Timestamp" in df.columns:
    df.drop(columns=["Timestamp"], inplace=True)
    print("✔ Dropped Timestamp column")

# -------------------------
# Separate features & labels
# -------------------------
label_col = "Label"
if label_col not in df.columns:
    raise ValueError("❌ Label column not found!")

X = df.drop(columns=[label_col])
y = df[label_col]

# Numeric-only + cleaning
X = X.select_dtypes(include=[np.number])
X.replace([np.inf, -np.inf], np.nan, inplace=True)
X.fillna(0, inplace=True)

print(f"✔ Cleaned features | Final feature count: {X.shape[1]}")

# Save feature names (useful for interpretation)
with open(os.path.join(DATA_DIR, "feature_names.txt"), "w") as f:
    for col in X.columns:
        f.write(col + "\n")

# -------------------------
# Train / Test split (FIXED & REPRODUCIBLE)
# -------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

print(f"📊 Train samples: {X_train.shape[0]:,}")
print(f"📊 Test samples : {X_test.shape[0]:,}")

# -------------------------
# Standardization
# -------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.joblib"))
print("✔ Saved StandardScaler")

# -------------------------
# PCA (retain 95% variance)
# -------------------------
pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

joblib.dump(pca, os.path.join(MODELS_DIR, "pca.joblib"))
print("✔ Saved PCA model")

# -------------------------
# PCA METRICS (IMPORTANT)
# -------------------------
original_dims = X_train_scaled.shape[1]
reduced_dims = pca.n_components_
explained_variance = np.sum(pca.explained_variance_ratio_) * 100
reduction_percent = (1 - reduced_dims / original_dims) * 100

print("\n📊 PCA METRICS")
print(f"Original dimensions      : {original_dims}")
print(f"Reduced dimensions       : {reduced_dims}")
print(f"Explained variance       : {explained_variance:.2f}%")
print(f"Dimensionality reduction : {reduction_percent:.2f}%")

# Save PCA metrics to CSV (for paper tables)
pca_metrics_df = pd.DataFrame([{
    "original_features": original_dims,
    "pca_components": reduced_dims,
    "explained_variance_percent": round(explained_variance, 2),
    "dimensionality_reduction_percent": round(reduction_percent, 2)
}])

pca_metrics_path = os.path.join(RESULTS_DIR, "pca_metrics.csv")
pca_metrics_df.to_csv(pca_metrics_path, index=False)
print(f"📄 PCA metrics saved to {pca_metrics_path}")

# -------------------------
# PCA SCREE PLOT (for paper)
# -------------------------
plt.figure(figsize=(7, 5))
plt.plot(
    np.cumsum(pca.explained_variance_ratio_),
    marker="o",
    linestyle="--"
)
plt.axhline(y=0.95, color="r", linestyle=":")
plt.xlabel("Number of PCA Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA Scree Plot (95% Variance Threshold)")
plt.grid(alpha=0.3)

scree_plot_path = os.path.join(RESULTS_DIR, "pca_scree_plot.png")
plt.tight_layout()
plt.savefig(scree_plot_path, dpi=150)
plt.close()

print(f"📈 PCA scree plot saved to {scree_plot_path}")

# -------------------------
# Save outputs for ALL models
# -------------------------
np.save(os.path.join(DATA_DIR, "X_train_pca.npy"), X_train_pca)
np.save(os.path.join(DATA_DIR, "X_test_pca.npy"), X_test_pca)

np.save(os.path.join(DATA_DIR, "X_train_scaled.npy"), X_train_scaled)
np.save(os.path.join(DATA_DIR, "X_test_scaled.npy"), X_test_scaled)

np.save(os.path.join(DATA_DIR, "y_train.npy"), y_train.values)
np.save(os.path.join(DATA_DIR, "y_test.npy"), y_test.values)

print("\n✅ PREPROCESSING COMPLETE")
print("➡ Outputs ready for Random Forest, Naive Bayes, SVM, and Deep Learning models")
