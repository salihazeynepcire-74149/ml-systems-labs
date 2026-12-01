import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import yaml
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from torch.profiler import profile, ProfilerActivity
from model import SalihaCNN
from dataset import create_dataloaders
from train import set_seed, build_optimizer


def run_profiler():
    with open("configs/baseline.yaml", "r") as file:
        config = yaml.safe_load(file)

    set_seed(config["experiment"]["seed"])

    torch.set_num_threads(
        config["training"]["cpu_threads"]
    )

    output_dir = Path("results/profiling")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, _, _ = create_dataloaders(config)

    model = SalihaCNN()
    model.train()

    optimizer = build_optimizer(
        model, config["training"]
    )

    criterion = nn.CrossEntropyLoss()

    iterator = iter(train_loader)

    def training_step(images, labels):
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        return loss.item()

    print("Starting PyTorch profiler...")
    print("Device: CPU")
    print("Warm-up steps: 5")
    print("Profiled steps: 20")

    for _ in range(5):
        images, labels = next(iterator)
        training_step(images, labels)

    losses = []

    start = time.perf_counter()

    with profile(
        activities=[ProfilerActivity.CPU],
        record_shapes=True,
        profile_memory=True,
        with_flops=True
    ) as prof:

        for step in range(20):
            images, labels = next(iterator)

            with torch.profiler.record_function(
                "training_step"
            ):
                loss = training_step(images, labels)

            losses.append(loss)
            prof.step()

            print(
                f"Profile step {step + 1}/20 | "
                f"Loss: {loss:.4f}"
            )

    duration = time.perf_counter() - start

    events = prof.key_averages()

    profiler_table = events.table(
        sort_by="self_cpu_time_total",
        row_limit=30
    )

    print("\nTop CPU Operations:")
    print(profiler_table)

    with open(
        output_dir / "profiler_table.txt", "w"
    ) as file:
        file.write(profiler_table)

    prof.export_chrome_trace(
        str(output_dir / "training_trace.json")
    )

    rows = []

    for event in events:
        rows.append({
            "operation": event.key,
            "calls": event.count,
            "self_cpu_time_ms":
                event.self_cpu_time_total / 1000,
            "total_cpu_time_ms":
                event.cpu_time_total / 1000,
            "self_cpu_memory_bytes":
                event.self_cpu_memory_usage,
            "total_cpu_memory_bytes":
                event.cpu_memory_usage,
            "flops": event.flops or 0
        })

    df = pd.DataFrame(rows)

    df = df.sort_values(
        "self_cpu_time_ms",
        ascending=False
    )

    df.to_csv(
        output_dir / "profiler_operations.csv",
        index=False
    )

    top_cpu = df.head(10).sort_values(
        "self_cpu_time_ms"
    )

    plt.figure(figsize=(11, 6))

    plt.barh(
        top_cpu["operation"],
        top_cpu["self_cpu_time_ms"],
        color="steelblue"
    )

    plt.xlabel("Self CPU Time (ms)")
    plt.title("Top 10 CPU Operations")
    plt.tight_layout()

    plt.savefig(
        output_dir / "cpu_operations.png",
        dpi=160
    )

    plt.close()

    top_memory = df.sort_values(
        "self_cpu_memory_bytes",
        ascending=False
    ).head(10).sort_values(
        "self_cpu_memory_bytes"
    )

    plt.figure(figsize=(11, 6))

    plt.barh(
        top_memory["operation"],
        top_memory["self_cpu_memory_bytes"] / 1024**2,
        color="darkorange"
    )

    plt.xlabel("Self CPU Memory (MiB)")
    plt.title("Top 10 Memory Operations")
    plt.tight_layout()

    plt.savefig(
        output_dir / "memory_operations.png",
        dpi=160
    )

    plt.close()

    summary = {
        "model": "SalihaCNN",
        "device": "CPU",
        "cpu_threads": torch.get_num_threads(),
        "batch_size": config["data"]["batch_size"],
        "warmup_steps": 5,
        "profiled_steps": 20,
        "profiling_duration_seconds": duration,
        "mean_profiled_loss": sum(losses) / len(losses),
        "top_cpu_operation": str(
            df.iloc[0]["operation"]
        ),
        "top_cpu_self_time_ms": float(
            df.iloc[0]["self_cpu_time_ms"]
        ),
        "reported_operator_flops": int(
            df["flops"].sum()
        )
    }

    with open(
        output_dir / "profiler_summary.json", "w"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nProfiler Summary:")
    print(json.dumps(summary, indent=4))
    print("\nProfiling completed successfully.")


if __name__ == "__main__":
    run_profiler()