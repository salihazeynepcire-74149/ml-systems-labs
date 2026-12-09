from pathlib import Path
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

OUT = Path("results/load_testing")

rows = []

for users in [1, 10, 50, 100]:
    df = pd.read_csv(OUT / f"users_{users}_stats.csv")
    row = df[df["Name"] == "Aggregated"].iloc[0]

    rows.append({
        "users": users,
        "requests": int(row["Request Count"]),
        "failures": int(row["Failure Count"]),
        "mean_ms": row["Average Response Time"],
        "p50_ms": row["50%"],
        "p95_ms": row["95%"],
        "p99_ms": row["99%"],
        "requests_per_second": row["Requests/s"]
    })

summary = pd.DataFrame(rows)

summary.to_csv(
    OUT / "load_test_summary.csv", index=False
)

print(summary.to_string(index=False))
print("\nTotal requests:", summary["requests"].sum())
print("Total failures:", summary["failures"].sum())

# Latency percentiles

plt.figure(figsize=(9, 5))

for column, label in [
    ("p50_ms", "P50"),
    ("p95_ms", "P95"),
    ("p99_ms", "P99")
]:
    plt.plot(
        summary["users"],
        summary[column],
        marker="o",
        label=label
    )

plt.xlabel("Concurrent Users")
plt.ylabel("Latency (ms)")
plt.title("API Latency Under Concurrent Load")
plt.xticks([1, 10, 50, 100])
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(OUT / "latency_percentiles.png", dpi=200)
plt.close()

# Throughput

plt.figure(figsize=(9, 5))
plt.bar(
    summary["users"].astype(str),
    summary["requests_per_second"]
)
plt.xlabel("Concurrent Users")
plt.ylabel("Requests per Second")
plt.title("API Throughput")
plt.tight_layout()
plt.savefig(OUT / "throughput.png", dpi=200)
plt.close()

# Lab 9 comparison

lab09 = pd.read_csv(
    "../lab09/results/latency/latency_summary.csv"
).iloc[0]

comparison = pd.DataFrame([
    {
        "scenario": "Lab 9 - Offline",
        "p50_ms": lab09["p50_ms"],
        "p95_ms": lab09["p95_ms"],
        "p99_ms": lab09["p99_ms"]
    }
] + [
    {
        "scenario": f"Lab 10 - {int(row.users)} users",
        "p50_ms": row.p50_ms,
        "p95_ms": row.p95_ms,
        "p99_ms": row.p99_ms
    }
    for row in summary.itertuples()
])

comparison.to_csv(
    OUT / "lab09_comparison.csv", index=False
)

comparison.set_index("scenario").plot(
    kind="bar", figsize=(11, 6)
)

plt.ylabel("Latency (ms)")
plt.title("Offline Inference vs Online API Latency")
plt.yscale("log")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(OUT / "lab09_comparison.png", dpi=200)
plt.close()

print("\nLab 9 comparison:")
print(comparison.to_string(index=False))
print("\nAll load testing plots generated successfully.")
