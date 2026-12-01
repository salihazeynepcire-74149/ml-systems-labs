import copy
import json
import subprocess
import sys
from pathlib import Path

import yaml
import pandas as pd
import mlflow
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    baseline = yaml.safe_load(
        Path("configs/baseline.yaml").read_text()
    )

    output = Path("results/gradient_accumulation")
    output.mkdir(parents=True, exist_ok=True)

    config = copy.deepcopy(baseline)

    name = "Gradient_Accumulation_64x4"

    config["experiment"]["name"] = name
    config["data"]["batch_size"] = 64
    config["training"]["epochs"] = 5
    config["training"]["gradient_accumulation_steps"] = 4
    config["checkpoint"]["save_every_epoch"] = False

    config_path = Path("configs/gradient_accumulation.yaml")

    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False)
    )

    subprocess.run([
        sys.executable,
        "-u",
        "train.py",
        "--config",
        str(config_path)
    ], check=True)

    experiments = [
        ("Batch_Size_64", 64, 1),
        ("Batch_Size_256", 256, 1),
        (name, 64, 4)
    ]

    results = []
    histories = []

    for experiment, batch, accumulation in experiments:

        folder = Path("results") / experiment

        metrics = json.loads(
            (folder / "metrics.json").read_text()
        )

        history = pd.read_csv(
            folder / "training_history.csv"
        )

        history["experiment"] = experiment
        histories.append(history)

        results.append({
            "experiment": experiment,
            "batch_size": batch,
            "accumulation_steps": accumulation,
            "effective_batch_size": batch * accumulation,
            "final_train_loss": history.iloc[-1]["train_loss"],
            "final_validation_accuracy":
                history.iloc[-1]["val_accuracy"],
            "test_accuracy": metrics["test_accuracy"],
            "test_loss": metrics["test_loss"],
            "throughput_samples_per_second":
                54000 * len(history) /
                history["duration_seconds"].sum(),
            "training_duration_seconds":
                metrics["training_duration_seconds"]
        })

    df = pd.DataFrame(results)

    df.to_csv(
        output / "comparison.csv",
        index=False
    )

    history = pd.concat(histories, ignore_index=True)

    history.to_csv(
        output / "training_histories.csv",
        index=False
    )

    for column in [
        "train_loss",
        "val_loss",
        "train_accuracy",
        "val_accuracy"
    ]:

        plt.figure(figsize=(9, 5))

        for experiment, group in history.groupby("experiment"):
            plt.plot(
                group["epoch"],
                group[column],
                marker="o",
                label=experiment
            )

        plt.xlabel("Epoch")
        plt.ylabel(column.replace("_", " ").title())
        plt.title("Gradient Accumulation Comparison")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            output / f"{column}.png",
            dpi=160
        )

        plt.close()

    direct = df.iloc[1]["test_accuracy"]
    accumulated = df.iloc[2]["test_accuracy"]

    difference = abs(direct - accumulated)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Lab06_74149")

    with mlflow.start_run(
        run_name="Gradient_Accumulation_Comparison"
    ):
        mlflow.log_param("micro_batch_size", 64)
        mlflow.log_param("accumulation_steps", 4)
        mlflow.log_param("effective_batch_size", 256)
        mlflow.log_metric(
            "accuracy_difference",
            float(difference)
        )
        mlflow.log_artifacts(str(output))

    print("\nGradient Accumulation Results:")
    print(df.to_string(index=False))

    print(
        "\nAbsolute accuracy difference:",
        f"{difference * 100:.4f} percentage points"
    )

    print("\nGradient accumulation study completed successfully.")


if __name__ == "__main__":
    main()
