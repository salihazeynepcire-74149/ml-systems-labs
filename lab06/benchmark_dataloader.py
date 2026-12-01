import time
import copy
from pathlib import Path

import torch
import yaml
import pandas as pd
import mlflow
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from dataset import create_dataloaders
from train import set_seed


def main():
    with open("configs/baseline.yaml") as file:
        baseline = yaml.safe_load(file)

    output = Path("results/dataloader_benchmark")
    output.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(4)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Lab06_74149")

    results = []

    for workers in [0, 1, 2, 4, 8]:
        config = copy.deepcopy(baseline)
        config["data"]["num_workers"] = workers

        set_seed(config["experiment"]["seed"])

        loader, _, _ = create_dataloaders(config)

        print(f"\nTesting num_workers={workers}")

        for repeat in range(3):
            start = time.perf_counter()
            samples = 0

            for images, labels in loader:
                samples += labels.size(0)

            duration = time.perf_counter() - start

            throughput = samples / duration

            results.append({
                "num_workers": workers,
                "repeat": repeat + 1,
                "samples": samples,
                "duration_seconds": duration,
                "throughput_samples_per_second": throughput
            })

            print(
                f"Repeat {repeat + 1}/3 | "
                f"Time: {duration:.3f}s | "
                f"Throughput: {throughput:.2f} samples/s"
            )

    df = pd.DataFrame(results)

    df.to_csv(
        output / "raw_measurements.csv",
        index=False
    )

    summary = df.groupby("num_workers").agg(
        mean_duration_seconds=("duration_seconds", "mean"),
        mean_throughput=(
            "throughput_samples_per_second", "mean"
        ),
        std_throughput=(
            "throughput_samples_per_second", "std"
        )
    ).reset_index()

    summary.to_csv(
        output / "worker_comparison.csv",
        index=False
    )

    best = summary.loc[
        summary["mean_throughput"].idxmax()
    ]

    plt.figure(figsize=(8, 5))
    plt.errorbar(
        summary["num_workers"],
        summary["mean_throughput"],
        yerr=summary["std_throughput"],
        marker="o",
        capsize=4
    )
    plt.xticks([0, 1, 2, 4, 8])
    plt.xlabel("Number of Workers")
    plt.ylabel("Throughput (samples/s)")
    plt.title("DataLoader Worker Comparison")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output / "worker_throughput.png", dpi=160)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        summary["num_workers"],
        summary["mean_duration_seconds"],
        marker="o"
    )
    plt.xticks([0, 1, 2, 4, 8])
    plt.xlabel("Number of Workers")
    plt.ylabel("Duration (seconds)")
    plt.title("Data Loading Duration")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output / "worker_duration.png", dpi=160)
    plt.close()

    with mlflow.start_run(run_name="DataLoader_Benchmark"):
        mlflow.log_param("batch_size", 64)
        mlflow.log_param("repeats", 3)
        mlflow.log_param("worker_counts", "0,1,2,4,8")
        mlflow.log_metric(
            "best_num_workers",
            int(best["num_workers"])
        )
        mlflow.log_metric(
            "best_throughput",
            float(best["mean_throughput"])
        )
        mlflow.log_artifacts(str(output))

    print("\nFinal Worker Comparison:")
    print(summary.to_string(index=False))

    print("\nBest worker count:", int(best["num_workers"]))
    print("Best throughput:", best["mean_throughput"])
    print("\nDataLoader benchmark completed successfully.")


if __name__ == "__main__":
    main()