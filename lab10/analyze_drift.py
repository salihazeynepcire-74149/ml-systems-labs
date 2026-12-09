import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

OUT = Path("results/monitoring")

reference = json.loads(
    (OUT / "reference_distribution.json").read_text()
)["values"]

results = json.loads(
    (OUT / "drift_results.json").read_text()
)

normal = [
    json.loads(line)["input_mean"]
    for line in (OUT / "normal_requests.jsonl")
    .read_text().splitlines()
]

shifted = [
    json.loads(line)["input_mean"]
    for line in (OUT / "brightness_shift_requests.jsonl")
    .read_text().splitlines()
]

# Distribution comparison

plt.figure(figsize=(10, 6))

bins = np.linspace(-1, 1, 31)

plt.hist(
    reference, bins=bins,
    alpha=0.5, density=True,
    label="Training Reference"
)

plt.hist(
    normal, bins=bins,
    alpha=0.5, density=True,
    label="Normal Requests"
)

plt.hist(
    shifted, bins=bins,
    alpha=0.5, density=True,
    label="Brightness Shift"
)

plt.xlabel("Normalized Mean Pixel Intensity")
plt.ylabel("Density")
plt.title("Input Data Drift Detection")
plt.legend()
plt.tight_layout()
plt.savefig(OUT / "drift_distribution.png", dpi=200)
plt.close()

# Accuracy and confidence comparison

df = pd.DataFrame(results)

df.to_csv(
    OUT / "drift_summary.csv", index=False
)

df["accuracy"] *= 100
df["mean_confidence"] *= 100

df.set_index("scenario")[
    ["accuracy", "mean_confidence"]
].plot(kind="bar", figsize=(9, 5))

plt.ylabel("Percentage (%)")
plt.xlabel("Scenario")
plt.title("Model Performance Under Data Drift")
plt.ylim(0, 105)
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig(OUT / "drift_performance.png", dpi=200)
plt.close()

print("Drift analysis completed successfully.")
print(df.to_string(index=False))
