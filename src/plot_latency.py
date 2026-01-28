import pandas as pd
import matplotlib.pyplot as plt
import os

RESULTS_DIR = "results/latency"
OUTPUT_DIR = "results/comparison_plots"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(RESULTS_DIR, "latency_results.csv"))

# -------------------------
# Plot 1: Latency
# -------------------------
plt.figure(figsize=(8, 5))
bars = plt.bar(df["Model"], df["Latency (ms/flow)"])
plt.ylabel("Latency (ms per flow)")
plt.title("Inference Latency Comparison (Lower is Better)")

for bar, val in zip(bars, df["Latency (ms/flow)"]):
    plt.text(bar.get_x() + bar.get_width()/2, val, f"{val:.2f}", ha="center", va="bottom")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "latency_comparison.png"), dpi=150)
plt.close()

# -------------------------
# Plot 2: Throughput
# -------------------------
plt.figure(figsize=(8, 5))
bars = plt.bar(df["Model"], df["Throughput (flows/sec)"])
plt.ylabel("Flows per Second")
plt.title("Inference Throughput Comparison (Higher is Better)")

for bar, val in zip(bars, df["Throughput (flows/sec)"]):
    plt.text(bar.get_x() + bar.get_width()/2, val, f"{val:.0f}", ha="center", va="bottom")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "throughput_comparison.png"), dpi=150)
plt.close()

print("✅ Latency & throughput plots generated.")
