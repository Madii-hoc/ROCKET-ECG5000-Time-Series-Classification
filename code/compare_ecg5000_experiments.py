import os
import glob
import pandas as pd
import matplotlib.pyplot as plt

# Find results from all three experiments
files = glob.glob("results_ecg5000*/metrics_summary.csv")

if not files:
    raise FileNotFoundError("No experiment metrics files found.")

results = []

for file in files:
    df = pd.read_csv(file)
    results.append(df)

comparison = pd.concat(results, ignore_index=True)
comparison = comparison.sort_values("num_kernels")

os.makedirs("analysis_ecg5000", exist_ok=True)

# Save comparison table
comparison.to_csv(
    "analysis_ecg5000/experiment_comparison.csv",
    index=False
)

print("\nEXPERIMENT COMPARISON")
print(comparison[
    ["num_kernels", "accuracy", "macro_f1",
     "weighted_f1", "training_seconds",
     "testing_seconds", "total_seconds"]
].to_string(index=False))

# Accuracy comparison
plt.figure(figsize=(8, 5))
plt.plot(
    comparison["num_kernels"],
    comparison["accuracy"] * 100,
    marker="o"
)
plt.xlabel("Number of ROCKET Kernels")
plt.ylabel("Accuracy (%)")
plt.title("ROCKET Accuracy Comparison - ECG5000")
plt.grid(True)
plt.savefig("analysis_ecg5000/accuracy_comparison.png",
            dpi=300, bbox_inches="tight")
plt.close()

# Macro F1 comparison
plt.figure(figsize=(8, 5))
plt.plot(
    comparison["num_kernels"],
    comparison["macro_f1"] * 100,
    marker="o"
)
plt.xlabel("Number of ROCKET Kernels")
plt.ylabel("Macro F1 (%)")
plt.title("ROCKET Macro F1 Comparison - ECG5000")
plt.grid(True)
plt.savefig("analysis_ecg5000/macro_f1_comparison.png",
            dpi=300, bbox_inches="tight")
plt.close()

# Execution time comparison
plt.figure(figsize=(8, 5))
plt.plot(
    comparison["num_kernels"],
    comparison["total_seconds"],
    marker="o"
)
plt.xlabel("Number of ROCKET Kernels")
plt.ylabel("Execution Time (seconds)")
plt.title("ROCKET Execution Time - ECG5000")
plt.grid(True)
plt.savefig("analysis_ecg5000/execution_time.png",
            dpi=300, bbox_inches="tight")
plt.close()

# Confusion matrix from 10,000-kernel experiment
cm = pd.read_csv(
    "results_ecg5000_10000/confusion_matrix.csv",
    index_col=0
)

plt.figure(figsize=(8, 6))
plt.imshow(cm.values, interpolation="nearest")
plt.colorbar()
plt.xticks(range(len(cm.columns)), cm.columns, rotation=45)
plt.yticks(range(len(cm.index)), cm.index)

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(j, i, cm.iloc[i, j],
                 ha="center", va="center")

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("ROCKET Confusion Matrix - ECG5000")
plt.tight_layout()
plt.savefig("analysis_ecg5000/confusion_matrix.png",
            dpi=300, bbox_inches="tight")
plt.close()

print("\nAll graphs and comparison files generated successfully!")