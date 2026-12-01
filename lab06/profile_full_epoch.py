import time
from pathlib import Path

import torch
import yaml
import pandas as pd
import mlflow
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from model import SalihaCNN
from dataset import create_dataloaders
from train import set_seed, build_optimizer


def main():
    with open("configs/baseline.yaml") as f:
        config = yaml.safe_load(f)

    set_seed(config["experiment"]["seed"])
    torch.set_num_threads(
        config["training"]["cpu_threads"]
    )

    output = Path("results/full_epoch_profile")
    output.mkdir(parents=True, exist_ok=True)

    loader, _, _ = create_dataloaders(config)

    model = SalihaCNN()
    model.train()

    optimizer = build_optimizer(
        model, config["training"]
    )

    criterion = torch.nn.CrossEntropyLoss()

    phases = {
        "Data Loading": 0.0,
        "Forward Pass": 0.0,
        "Backward Pass": 0.0,
        "Optimizer Step": 0.0
    }

    batch_records = []

    print("Starting memory-efficient full epoch profiling...")
    print("Total batches:", len(loader))

    epoch_start = time.perf_counter()

    start = time.perf_counter()
    iterator = iter(loader)
    phases["Data Loading"] += time.perf_counter() - start

    for step in range(len(loader)):

        start = time.perf_counter()
        images, labels = next(iterator)
        data_time = time.perf_counter() - start

        start = time.perf_counter()
        outputs = model(images)
        loss = criterion(outputs, labels)
        forward_time = time.perf_counter() - start

        start = time.perf_counter()
        loss.backward()
        backward_time = time.perf_counter() - start

        start = time.perf_counter()
        optimizer.step()
        optimizer.zero_grad()
        optimizer_time = time.perf_counter() - start

        phases["Data Loading"] += data_time
        phases["Forward Pass"] += forward_time
        phases["Backward Pass"] += backward_time
        phases["Optimizer Step"] += optimizer_time

        batch_records.append({
            "batch": step + 1,
            "data_loading_ms": data_time * 1000,
            "forward_ms": forward_time * 1000,
            "backward_ms": backward_time * 1000,
            "optimizer_ms": optimizer_time * 1000
        })

        if (step + 1) % 100 == 0:
            print(f"Batch {step + 1}/{len(loader)}")

    epoch_duration = time.perf_counter() - epoch_start

    total = sum(phases.values())

    rows = [
        {
            "phase": name,
            "duration_seconds": duration,
            "share_percent": duration / total * 100
        }
        for name, duration in phases.items()
    ]

    df = pd.DataFrame(rows)

    df.to_csv(
        output / "phase_breakdown.csv",
        index=False
    )

    pd.DataFrame(batch_records).to_csv(
        output / "batch_timings.csv",
        index=False
    )

    plt.figure(figsize=(8, 6))

    plt.pie(
        df["duration_seconds"],
        labels=df["phase"],
        autopct="%1.1f%%",
        startangle=90
    )

    plt.title("Full Epoch Training Time Breakdown")
    plt.tight_layout()

    plt.savefig(
        output / "phase_breakdown.png",
        dpi=160
    )

    plt.close()

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("Lab06_74149")

    with mlflow.start_run(
        run_name="Full_Epoch_Phase_Timing"
    ):
        mlflow.log_param("profiled_batches", len(loader))
        mlflow.log_param(
            "batch_size",
            config["data"]["batch_size"]
        )
        mlflow.log_param("method", "perf_counter")

        for row in rows:
            name = row["phase"].lower().replace(" ", "_")

            mlflow.log_metric(
                name + "_seconds",
                row["duration_seconds"]
            )

            mlflow.log_metric(
                name + "_percent",
                row["share_percent"]
            )

        mlflow.log_metric(
            "epoch_wall_seconds",
            epoch_duration
        )

        mlflow.log_artifacts(str(output))

    print("\nFull Epoch Profile Results:")
    print(df.to_string(index=False))

    print("\nMeasured phase time:", total)
    print("Epoch wall time:", epoch_duration)
    print("Total batches measured:", len(batch_records))
    print("\nFull epoch profiling completed successfully.")


if __name__ == "__main__":
    main()