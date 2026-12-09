import copy
import json
import subprocess
import sys
import time
from pathlib import Path

import yaml
import psutil
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    with open("configs/baseline.yaml") as f:
        baseline = yaml.safe_load(f)

    output = Path("results/batch_size_study")
    output.mkdir(parents=True, exist_ok=True)

    results = []

    for batch_size in [32, 64, 128, 256, 512]:

        config = copy.deepcopy(baseline)
        name = f"Batch_Size_{batch_size}"

        config["experiment"]["name"] = name
        config["data"]["batch_size"] = batch_size
        config["training"]["epochs"] = 5
        config["checkpoint"]["save_every_epoch"] = False

        config_path = Path(
            f"configs/batch_{batch_size}.yaml"
        )

        with open(config_path, "w") as f:
            yaml.safe_dump(config, f, sort_keys=False)

        print(f"\nStarting batch size {batch_size}")

        process = subprocess.Popen([
            sys.executable,
            "-u",
            "train.py",
            "--config",
            str(config_path)
        ])

        monitored = psutil.Process(process.pid)
        peak_memory = 0

        while process.poll() is None:
            try:
                memory = monitored.memory_info().rss

                for child in monitored.children(
                    recursive=True
                ):
                    try:
                        memory += child.memory_info().rss
                    except psutil.Error:
                        pass

                peak_memory = max(peak_memory, memory)

            except psutil.Error:
                pass

            time.sleep(0.05)

        if process.returncode != 0:
            raise RuntimeError(
                f"Training failed for batch {batch_size}"
            )

        result_dir = Path("results") / name

        with open(result_dir / "metrics.json") as f:
            metrics = json.load(f)

        history = pd.read_csv(
            result_dir / "training_history.csv"
        )

        throughput = (
            54000 * len(history)
            / history["duration_seconds"].sum()
        )

        results.append({
            "batch_size": batch_size,
            "epochs": 5,
            "throughput_samples_per_second": throughput,
            "peak_memory_mib": peak_memory / 1024**2,
            "final_train_accuracy":
                history.iloc[-1]["train_accuracy"],
            "final_validation_accuracy":
                history.iloc[-1]["val_accuracy"],
            "best_validation_accuracy":
                metrics["best_validation_accuracy"],
            "test_accuracy": metrics["test_accuracy"],
            "training_duration_seconds":
                metrics["training_duration_seconds"]
        })

        pd.DataFrame(results).to_csv(
            output / "batch_size_comparison.csv",
            index=False
        )

        print(f"Batch size {batch_size} completed.")

    df = pd.DataFrame(results)

    plots = [
        (
            "throughput_samples_per_second",
            "Throughput (samples/s)",
            "throughput.png"
        ),
        (
            "peak_memory_mib",
            "Peak Process Memory (MiB)",
            "memory.png"
        ),
        (
            "final_validation_accuracy",
            "Final Validation Accuracy",
            "accuracy.png"
        )
    ]

    for column, label, filename in plots:

        plt.figure(figsize=(8, 5))

        plt.plot(
            df["batch_size"],
            df[column],
            marker="o"
        )

        plt.xscale("log", base=2)
        plt.xticks(
            [32, 64, 128, 256, 512],
            [32, 64, 128, 256, 512]
        )

        plt.xlabel("Batch Size")
        plt.ylabel(label)
        plt.title(f"Batch Size vs {label}")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(output / filename, dpi=160)
        plt.close()

    print("\nFinal Batch Size Comparison:")
    print(df.to_string(index=False))
    print("\nBatch size study completed successfully.")


if __name__ == "__main__":
    main()