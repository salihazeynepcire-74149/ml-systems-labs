import copy
import json
import subprocess
import sys
from pathlib import Path

import yaml
import numpy as np
import pandas as pd
import mlflow
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def run(config, filename):

    path = Path("configs") / filename

    path.write_text(
        yaml.safe_dump(config, sort_keys=False)
    )

    subprocess.run([
        sys.executable,
        "-u",
        "train.py",
        "--config",
        str(path)
    ], check=True)


def main():

    baseline = yaml.safe_load(
        Path("configs/baseline.yaml").read_text()
    )

    output = Path("results/checkpoint_recovery")
    output.mkdir(parents=True, exist_ok=True)

    partial = copy.deepcopy(baseline)

    partial["experiment"]["name"] = "Recovery_Partial"
    partial["training"]["epochs"] = 3
    partial["checkpoint"]["save_every_epoch"] = True

    print("\nStage 1: Training until epoch 3")

    run(partial, "recovery_partial.yaml")

    checkpoint = Path(
        "checkpoints/Recovery_Partial/epoch_3.pt"
    )

    assert checkpoint.exists(), "Checkpoint not found"

    print("\nCheckpoint saved:", checkpoint)
    print("\nStage 2: Resuming from epoch 3")

    resumed = copy.deepcopy(baseline)

    resumed["experiment"]["name"] = "Recovery_Resumed"
    resumed["training"]["epochs"] = 5
    resumed["checkpoint"]["resume"] = str(checkpoint)

    run(resumed, "recovery_resumed.yaml")

    reference_dir = Path(
        "results/Lab06_Training_Pipeline_74149"
    )

    resumed_dir = Path("results/Recovery_Resumed")

    reference = pd.read_csv(
        reference_dir / "training_history.csv"
    )

    recovered = pd.read_csv(
        resumed_dir / "training_history.csv"
    )

    assert recovered["epoch"].tolist() == [1, 2, 3, 4, 5]

    columns = [
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy"
    ]

    differences = {}

    for column in columns:

        differences[column] = float(
            np.max(
                np.abs(
                    reference[column].to_numpy()
                    - recovered[column].to_numpy()
                )
            )
        )

        plt.figure(figsize=(8, 5))

        plt.plot(
            reference["epoch"],
            reference[column],
            marker="o",
            label="Uninterrupted Training"
        )

        plt.plot(
            recovered["epoch"],
            recovered[column],
            marker="x",
            linestyle="--",
            label="Resumed Training"
        )

        plt.axvline(
            3,
            linestyle=":",
            label="Checkpoint"
        )

        plt.xlabel("Epoch")
        plt.ylabel(column.replace("_", " ").title())
        plt.title("Checkpoint Recovery Comparison")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            output / f"{column}.png",
            dpi=160
        )

        plt.close()

    ref_metrics = json.loads(
        (reference_dir / "metrics.json").read_text()
    )

    res_metrics = json.loads(
        (resumed_dir / "metrics.json").read_text()
    )

    summary = {
        "interruption_epoch": 3,
        "resumed_from_epoch": 4,
        "completed_epochs": 5,
        "reference_test_accuracy":
            ref_metrics["test_accuracy"],
        "resumed_test_accuracy":
            res_metrics["test_accuracy"],
        "accuracy_difference": abs(
            ref_metrics["test_accuracy"]
            - res_metrics["test_accuracy"]
        ),
        "maximum_curve_differences": differences,
        "curves_match": all(
            value < 1e-6
            for value in differences.values()
        )
    }

    (output / "recovery_summary.json").write_text(
        json.dumps(summary, indent=4)
    )

    reference["experiment"] = "Uninterrupted"
    recovered["experiment"] = "Resumed"

    pd.concat(
        [reference, recovered],
        ignore_index=True
    ).to_csv(
        output / "comparison.csv",
        index=False
    )

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Lab06_74149")

    with mlflow.start_run(
        run_name="Checkpoint_Recovery_Comparison"
    ):
        mlflow.log_param("interruption_epoch", 3)

        mlflow.log_metric(
            "accuracy_difference",
            summary["accuracy_difference"]
        )

        for name, value in differences.items():
            mlflow.log_metric(
                name + "_max_difference",
                value
            )

        mlflow.log_artifacts(str(output))

    print("\nCheckpoint Recovery Results:")
    print(json.dumps(summary, indent=4))

    print("\nCheckpoint recovery study completed successfully.")


if __name__ == "__main__":
    main()
