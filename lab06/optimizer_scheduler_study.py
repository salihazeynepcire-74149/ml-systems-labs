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
    with open("configs/baseline.yaml") as f:
        baseline = yaml.safe_load(f)

    output = Path("results/optimizer_scheduler_study")
    output.mkdir(parents=True, exist_ok=True)

    results = []
    histories = []

    optimizers = ["SGD", "Adam"]
    schedulers = ["step", "cosine", "plateau"]

    for optimizer in optimizers:
        for scheduler in schedulers:

            config = copy.deepcopy(baseline)
            name = f"{optimizer}_{scheduler}_10epochs"

            config["experiment"]["name"] = name
            config["training"]["optimizer"] = optimizer
            config["training"]["scheduler"] = scheduler
            config["training"]["epochs"] = 10
            config["data"]["batch_size"] = 64

            config["training"]["learning_rate"] = (
                0.01 if optimizer == "SGD" else 0.001
            )

            config["training"]["step_size"] = 3
            config["training"]["gamma"] = 0.5
            config["checkpoint"]["save_every_epoch"] = False

            config_path = Path(f"configs/{name}.yaml")

            with open(config_path, "w") as f:
                yaml.safe_dump(config, f, sort_keys=False)

            print(f"\nStarting experiment: {name}")

            subprocess.run([
                sys.executable,
                "-u",
                "train.py",
                "--config",
                str(config_path)
            ], check=True)

            result_dir = Path("results") / name

            with open(result_dir / "metrics.json") as f:
                metrics = json.load(f)

            history = pd.read_csv(
                result_dir / "training_history.csv"
            )

            history["experiment"] = name
            histories.append(history)

            results.append({
                "experiment": name,
                "optimizer": optimizer,
                "scheduler": scheduler,
                "epochs": 10,
                "initial_learning_rate":
                    config["training"]["learning_rate"],
                "final_train_loss":
                    history.iloc[-1]["train_loss"],
                "final_validation_loss":
                    history.iloc[-1]["val_loss"],
                "final_validation_accuracy":
                    history.iloc[-1]["val_accuracy"],
                "best_validation_accuracy":
                    metrics["best_validation_accuracy"],
                "test_accuracy":
                    metrics["test_accuracy"],
                "test_loss":
                    metrics["test_loss"],
                "training_duration_seconds":
                    metrics["training_duration_seconds"]
            })

            pd.DataFrame(results).to_csv(
                output / "comparison.csv",
                index=False
            )

            print(f"Completed: {name}")

    df = pd.DataFrame(results)

    all_history = pd.concat(
        histories,
        ignore_index=True
    )

    all_history.to_csv(
        output / "all_training_histories.csv",
        index=False
    )

    plots = [
        ("train_loss", "Training Loss"),
        ("val_loss", "Validation Loss"),
        ("train_accuracy", "Training Accuracy"),
        ("val_accuracy", "Validation Accuracy"),
        ("learning_rate", "Learning Rate")
    ]

    for column, label in plots:

        plt.figure(figsize=(10, 6))

        for name, group in all_history.groupby("experiment"):

            plt.plot(
                group["epoch"],
                group[column],
                marker="o",
                label=name
            )

        plt.xlabel("Epoch")
        plt.ylabel(label)
        plt.title(f"Optimizer and Scheduler: {label}")

        if column == "learning_rate":
            plt.yscale("log")

        plt.legend(fontsize=8)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            output / f"{column}_comparison.png",
            dpi=160
        )

        plt.close()

    best = df.loc[df["best_validation_accuracy"].idxmax()]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Lab06_74149")

    with mlflow.start_run(
        run_name="Optimizer_Scheduler_Comparison"
    ):
        mlflow.log_param("experiments", len(df))
        mlflow.log_param(
            "best_optimizer",
            best["optimizer"]
        )
        mlflow.log_param(
            "best_scheduler",
            best["scheduler"]
        )
        mlflow.log_metric(
            "best_validation_accuracy",
            float(best["best_validation_accuracy"])
        )
        mlflow.log_artifacts(str(output))

    print("\nFinal Optimizer and Scheduler Comparison:")
    print(df.to_string(index=False))

    print("\nBest configuration based on validation accuracy:")
    print(best.to_string())

    print("\nOptimizer and scheduler study completed successfully.")


if __name__ == "__main__":
    main()