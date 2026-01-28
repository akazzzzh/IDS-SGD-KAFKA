import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ================================
# CONFIG
# ================================
RESULTS_DIR = "results"
TABLE_DIR = os.path.join(RESULTS_DIR, "tables")
os.makedirs(TABLE_DIR, exist_ok=True)

# ================================
# INPUT — USE YOUR VALUES HERE
# ================================

# Classification Report Data (copied from your results)
data = {
    "Attack Type": [
        "Benign", "DDOS attack-HOIC", "DDOS attack-LOIC-UDP",
        "DDoS attacks-LOIC-HTTP", "DoS attacks-GoldenEye",
        "DoS attacks-Hulk", "DoS attacks-SlowHTTPTest",
        "DoS attacks-Slowloris", "FTP-BruteForce", "SSH-Bruteforce"
    ],
    "Precision": [1.00, 1.00, 0.82, 1.00, 1.00, 1.00, 1.00, 0.99, 1.00, 1.00],
    "Recall":    [1.00, 1.00, 0.83, 1.00, 1.00, 1.00, 0.73, 0.99, 1.00, 1.00],
    "F1-Score":  [1.00, 1.00, 0.82, 1.00, 1.00, 1.00, 0.84, 0.99, 1.00, 1.00],
    "Support":   [519606, 39772, 346, 115073, 8281, 29040, 11, 1982, 38672, 37518]
}

df_perf = pd.DataFrame(data)

# Confusion Matrix (copied from your output)
conf_matrix = np.array([
[519573, 2, 0, 8, 0, 13, 0, 9, 0, 1],
[4, 39768, 0, 0, 0, 0, 0, 0, 0, 0],
[0, 0, 288, 58, 0, 0, 0, 0, 0, 0],
[4, 0, 65, 115004, 0, 0, 0, 0, 0, 0],
[7, 0, 0, 0, 8271, 2, 0, 1, 0, 0],
[8, 0, 0, 0, 1, 29031, 0, 0, 0, 0],
[3, 0, 0, 0, 0, 0, 8, 0, 0, 0],
[11, 0, 0, 0, 0, 0, 0, 1971, 0, 0],
[0, 0, 0, 0, 0, 0, 0, 0, 38672, 0],
[0, 0, 0, 0, 0, 0, 0, 0, 8, 37510]
])

# ================================
# TABLE 1 — Attack-wise Performance Table (PNG)
# ================================
plt.figure(figsize=(12, 4))
plt.title("Attack-wise Detection Performance", fontsize=14)

sns.heatmap(
    df_perf.set_index("Attack Type")[["Precision", "Recall", "F1-Score"]],
    annot=True, fmt=".2f", cmap="Blues"
)

plt.tight_layout()
plt.savefig(os.path.join(TABLE_DIR, "attack_wise_performance.png"), dpi=200)
plt.close()

# ================================
# TABLE 2 — Macro/Micro/Weighted Metrics
# ================================
macro_micro_data = pd.DataFrame({
    "Metric": ["Micro Average", "Macro Average", "Weighted Average"],
    "Precision": [1.00, 0.98, 1.00],
    "Recall":    [1.00, 0.96, 1.00],
    "F1-Score":  [1.00, 0.97, 1.00]
}).set_index("Metric")

plt.figure(figsize=(6, 3))
sns.heatmap(macro_micro_data, annot=True, fmt=".2f", cmap="Greens")
plt.title("Macro / Micro / Weighted Metrics")
plt.tight_layout()
plt.savefig(os.path.join(TABLE_DIR, "macro_micro_metrics.png"), dpi=200)
plt.close()

# ================================
# TABLE 3 — Class-wise Accuracy Table
# ================================
tp = np.diag(conf_matrix)
fn = conf_matrix.sum(axis=1) - tp
acc = tp / (tp + fn)

df_acc = pd.DataFrame({
    "Attack Type": df_perf["Attack Type"],
    "True Positives": tp,
    "False Negatives": fn,
    "Accuracy": np.round(acc, 4)
}).set_index("Attack Type")

plt.figure(figsize=(10, 4))
sns.heatmap(df_acc[["Accuracy"]], annot=True, fmt=".4f", cmap="Oranges")
plt.title("Attack-wise Detection Accuracy")
plt.tight_layout()
plt.savefig(os.path.join(TABLE_DIR, "attack_wise_accuracy.png"), dpi=200)
plt.close()

print("\n🎉 All research tables generated and saved in:", TABLE_DIR)
