import time
import numpy as np
import joblib
import os
import pandas as pd

# -------------------------
# Config
# -------------------------
DATA_DIR = "data"
MODELS_DIR = "models"
RESULTS_DIR = "results/latency"
os.makedirs(RESULTS_DIR, exist_ok=True)

N_RUNS = 1000  # repeat for stable average

# -------------------------
# Load data
# -------------------------
X_test_pca = np.load(os.path.join(DATA_DIR, "X_test_pca.npy"))

# Use only ONE sample to simulate real-time flow
X_single = X_test_pca[:1]

# -------------------------
# Load models
# -------------------------
models = {
    "Random Forest": joblib.load(os.path.join(MODELS_DIR, "rf_model.joblib")),
    "Naive Bayes": joblib.load(os.path.join(MODELS_DIR, "nb_model.joblib")),
    "SGDClassifier": joblib.load(os.path.join(MODELS_DIR, "sgd_model.joblib")),
    "XGBoost": joblib.load(os.path.join(MODELS_DIR, "xgb_model.joblib"))
}

# -------------------------
# Latency measurement
# -------------------------
def measure_latency(model, X, runs=1000):
    start = time.perf_counter()
    for _ in range(runs):
        model.predict(X)
    end = time.perf_counter()
    return (end - start) / runs  # seconds per prediction

results = []

for name, model in models.items():
    latency_sec = measure_latency(model, X_single, N_RUNS)
    latency_ms = latency_sec * 1000
    throughput = 1 / latency_sec

    results.append({
        "Model": name,
        "Latency (ms/flow)": latency_ms,
        "Throughput (flows/sec)": throughput
    })

    print(f"{name}: {latency_ms:.4f} ms | {throughput:.2f} flows/sec")

# -------------------------
# Save results
# -------------------------
df = pd.DataFrame(results)
df.to_csv(os.path.join(RESULTS_DIR, "latency_results.csv"), index=False)

print("\n✅ Latency benchmarking complete.")
print("Results saved to results/latency/latency_results.csv")
