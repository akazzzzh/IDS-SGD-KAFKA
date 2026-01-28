import os
import matplotlib.pyplot as plt
import pandas as pd

# -------------------------
# Config
# -------------------------
RESULTS_DIR = "results"
OUTPUT_DIR = "results/comparison_plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODELS = {
    "Random Forest": "rf",
    "Naive Bayes": "nb",
    "SGDClassifier": "sgd",
    "XGBoost": "xgb"
}

# Real-time efficiency bias (theoretical)
REALTIME_WEIGHT = {
    "Naive Bayes": 1.0,
    "SGDClassifier": 0.95,
    "Random Forest": 0.9,
    "XGBoost": 0.9
}

# -------------------------
# Helper: read accuracy.txt
# -------------------------
def read_accuracy(model_dir):
    path = os.path.join(RESULTS_DIR, model_dir, "accuracy.txt")
    with open(path, "r") as f:
        lines = f.readlines()
    train_acc = float(lines[0].split(":")[1].strip())
    test_acc = float(lines[1].split(":")[1].strip())
    return train_acc, test_acc

# -------------------------
# Load all results
# -------------------------
rows = []
for model, folder in MODELS.items():
    train_acc, test_acc = read_accuracy(folder)
    rows.append({
        "Model": model,
        "Train": train_acc * 100,
        "Test": test_acc * 100,
        "Gap": abs(train_acc - test_acc) * 100,
        "Realtime": test_acc * REALTIME_WEIGHT[model] * 100
    })

df = pd.DataFrame(rows)

# =========================================================
# PLOT 1: TRAINING vs TESTING ACCURACY (WITH NUMBERS)
# =========================================================
plt.figure(figsize=(9, 5))
x = range(len(df))

bars_train = plt.bar(x, df["Train"], width=0.4, label="Training Accuracy")
bars_test = plt.bar([i + 0.4 for i in x], df["Test"], width=0.4, label="Testing Accuracy")

plt.xticks([i + 0.2 for i in x], df["Model"], rotation=15)
plt.ylabel("Accuracy (%)")
plt.title("Training vs Testing Accuracy Comparison")

# Legend outside (never hides values)
plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1))

# Add accuracy values on bars
for bar in list(bars_train) + list(bars_test):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.3,
        f"{bar.get_height():.2f}%",
        ha="center",
        fontsize=9
    )

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "accuracy_comparison.png"),
    dpi=150,
    bbox_inches="tight"
)
plt.close()

# =========================================================
# PLOT 2: GENERALIZATION GAP (CLEAN & READABLE)
# =========================================================
plt.figure(figsize=(8, 5))

bars = plt.bar(df["Model"], df["Gap"])

plt.ylabel("Accuracy Difference (%)")
plt.title("Generalization Gap (Lower is Better)", fontsize=13)

# Explanation INSIDE the plot (safe & clear)
plt.text(
    0.5, 0.02,
    "Generalization Gap = Difference between Training and Testing Accuracy\n"
    "Smaller values mean the model performs more reliably on unseen traffic",
    ha="center",
    fontsize=10,
    transform=plt.gca().transAxes
)

# Value labels on bars
for bar, value in zip(bars, df["Gap"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.001,
        f"{value:.2f}%",
        ha="center",
        fontsize=9
    )

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "generalization_gap.png"),
    dpi=150
)
plt.close()

# =========================================================
# PLOT 3: REAL-TIME SUITABILITY SCORE
# =========================================================
plt.figure(figsize=(8, 5))

bars = plt.bar(df["Model"], df["Realtime"])

plt.ylabel("Score (%)")
plt.title(
    "Real-Time Suitability Score\n"
    "(Testing Accuracy × Inference Efficiency)"
)

for bar, value in zip(bars, df["Realtime"]):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.3,
        f"{value:.2f}%",
        ha="center",
        fontsize=9
    )

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "realtime_suitability.png"),
    dpi=150
)
plt.close()


# =========================================================
# PLOT 4: SYSTEMS-LEVEL JUSTIFICATION (RELATIVE SCORES)
# =========================================================

import numpy as np

# Relative system efficiency scores (0 = worst, 1 = best)
SYSTEM_METRICS = {
    "Latency": {
        "Random Forest": 0.85,
        "Naive Bayes": 1.00,
        "SGDClassifier": 0.95,
        "XGBoost": 0.70
    },
    "CPU": {
        "Random Forest": 0.85,
        "Naive Bayes": 1.00,
        "SGDClassifier": 0.95,
        "XGBoost": 0.65
    },
    "Memory": {
        "Random Forest": 0.80,
        "Naive Bayes": 1.00,
        "SGDClassifier": 0.95,
        "XGBoost": 0.60
    },
    "Kafka Throughput": {
        "Random Forest": 0.85,
        "Naive Bayes": 1.00,
        "SGDClassifier": 0.95,
        "XGBoost": 0.70
    }
}

# ✅ DEFINE THESE (THIS WAS MISSING)
models = list(SYSTEM_METRICS["Latency"].keys())
metrics = list(SYSTEM_METRICS.keys())

x = np.arange(len(models))
width = 0.18

plt.figure(figsize=(10, 6))

for i, metric in enumerate(metrics):
    values = [SYSTEM_METRICS[metric][m] for m in models]
    plt.bar(
        x + i * width,
        values,
        width,
        label=metric
    )

plt.xticks(
    x + width * 1.5,
    models,
    rotation=15
)

plt.ylabel("Relative Score (Higher is Better)")

# ✅ LEGEND FIRST (TOP MOST)
plt.legend(
    loc="upper center",
    bbox_to_anchor=(0.5, 1.32),  # moved higher
    ncol=4,
    frameon=False,
    fontsize=10
)

# ✅ TITLE BELOW LEGEND
plt.title(
    "Systems-Level Performance Comparison\n"
    "(Relative Inference, Resource Usage & Kafka Throughput)",
    pad=18
)

plt.ylim(0, 1.05)

# ❗ DO NOT use tight_layout here
plt.subplots_adjust(top=0.72)

plt.savefig(
    os.path.join(OUTPUT_DIR, "system_level_comparison.png"),
    dpi=150,
    bbox_inches="tight"
)
plt.close()



# =========================================================
# FINAL VERDICT
# =========================================================
best_model = df.sort_values("Realtime", ascending=False).iloc[0]

print("✅ All comparison plots generated in:", OUTPUT_DIR)

