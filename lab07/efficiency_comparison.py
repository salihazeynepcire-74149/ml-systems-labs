import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from codecarbon import OfflineEmissionsTracker
from models import TeacherCNN, StudentCNN, count_parameters
from dataset import get_dataloaders
from storage_latency import measure_latency, calculate_storage


def calculate_macs(model, sample):

    total = 0
    hooks = []

    def conv_hook(module, inputs, output):
        nonlocal total

        total += (
            output.numel()
            * (module.in_channels // module.groups)
            * module.kernel_size[0]
            * module.kernel_size[1]
        )

    def linear_hook(module, inputs, output):
        nonlocal total

        total += output.numel() * module.in_features

    for module in model.modules():

        if isinstance(module, nn.Conv2d):
            hooks.append(
                module.register_forward_hook(conv_hook)
            )

        elif isinstance(module, nn.Linear):
            hooks.append(
                module.register_forward_hook(linear_hook)
            )

    with torch.inference_mode():
        model(sample)

    for hook in hooks:
        hook.remove()

    return total


def measure_energy(model, sample, name, output):

    repetitions = 20000

    tracker = OfflineEmissionsTracker(
        country_iso_code="POL",
        project_name=name,
        output_dir=str(output),
        output_file=f"{name}_energy.csv",
        measure_power_secs=1,
        tracking_mode="machine",
        log_level="error",
        save_to_file=True
    )

    model.eval()

    with torch.inference_mode():
        for _ in range(20):
            model(sample)

    tracker.start()

    start = time.perf_counter()

    try:
        with torch.inference_mode():
            for _ in range(repetitions):
                model(sample)
    finally:
        duration = time.perf_counter() - start
        emissions = tracker.stop()

    energy_file = output / f"{name}_energy.csv"

    energy_data = pd.read_csv(energy_file).iloc[-1]

    energy_kwh = float(energy_data["energy_consumed"])

    return {
        "energy_repetitions": repetitions,
        "energy_duration_seconds": duration,
        "energy_kwh": energy_kwh,
        "energy_joules_per_inference": (
            energy_kwh * 3600000 / repetitions
        ),
        "emissions_kg": emissions
    }


def main():

    torch.manual_seed(42)
    torch.set_num_threads(4)

    output = Path("results/efficiency_comparison")
    output.mkdir(parents=True, exist_ok=True)

    _, test_loader = get_dataloaders()

    images, _ = next(iter(test_loader))
    sample = images[:1].contiguous()

    baseline = json.loads(
        Path("results/baseline/metrics.json").read_text()
    )

    unstructured = pd.read_csv(
        "results/unstructured_pruning/pruning_comparison.csv"
    )

    structured = pd.read_csv(
        "results/structured_pruning/structured_comparison.csv"
    )

    students = pd.read_csv(
        "results/knowledge_distillation/student_comparison.csv"
    )

    experiments = [{
        "name": "baseline",
        "model": TeacherCNN(),
        "path": "checkpoints/teacher_baseline.pt",
        "accuracy": baseline["test_accuracy"]
    }]

    for _, row in unstructured.iterrows():

        name = row["experiment"]

        experiments.append({
            "name": name,
            "model": TeacherCNN(),
            "path": (
                f"checkpoints/unstructured_pruning/{name}.pt"
            ),
            "accuracy": row["accuracy_after_finetuning"]
        })

    for _, row in structured.iterrows():

        name = row["experiment"]

        channels = (
            int(row["channels_1"]),
            int(row["channels_2"]),
            int(row["channels_3"])
        )

        experiments.append({
            "name": name,
            "model": TeacherCNN(channels=channels),
            "path": (
                f"checkpoints/structured_pruning/{name}.pt"
            ),
            "accuracy": row["accuracy_after_finetuning"]
        })

    for _, row in students.iterrows():

        name = row["model"]

        experiments.append({
            "name": name,
            "model": StudentCNN(),
            "path": f"checkpoints/{name}.pt",
            "accuracy": row["test_accuracy"]
        })

    results = []

    for experiment in experiments:

        name = experiment["name"]
        model = experiment["model"]
        checkpoint = Path(experiment["path"])

        print(f"\nEvaluating: {name}", flush=True)

        model.load_state_dict(
            torch.load(
                checkpoint,
                map_location="cpu",
                weights_only=True
            )
        )

        model.eval()

        parameters = count_parameters(model)

        macs = calculate_macs(model, sample)

        latency = measure_latency(model, sample)

        storage = calculate_storage(model)

        energy = measure_energy(
            model,
            sample,
            name,
            output
        )

        results.append({
            "model": name,
            "test_accuracy": experiment["accuracy"],
            "parameters": parameters,
            "model_size_bytes": checkpoint.stat().st_size,
            "dense_macs": macs,
            "estimated_flops": macs * 2,
            **storage,
            **latency,
            **energy
        })

        pd.DataFrame(results).to_csv(
            output / "final_comparison.csv",
            index=False
        )

        print(
            f"Accuracy: {experiment['accuracy'] * 100:.2f}%"
        )

        print("Parameters:", parameters)
        print("Dense MACs:", macs)

        print(
            f"Latency: {latency['mean_latency_ms']:.4f} ms"
        )

        print(
            "Energy per inference:",
            energy["energy_joules_per_inference"],
            "J",
            flush=True
        )

    df = pd.DataFrame(results)

    baseline_row = df[df["model"] == "baseline"].iloc[0]

    df["speedup"] = (
        baseline_row["mean_latency_ms"]
        / df["mean_latency_ms"]
    )

    df["compression_ratio"] = (
        baseline_row["model_size_bytes"]
        / df["model_size_bytes"]
    )

    df["parameter_reduction_percent"] = (
        1 - df["parameters"] / baseline_row["parameters"]
    ) * 100

    df.to_csv(
        output / "final_comparison.csv",
        index=False
    )

    comparisons = [
        ("test_accuracy", "Test Accuracy", "accuracy.png"),
        ("parameters", "Parameters", "parameters.png"),
        ("model_size_bytes", "Model Size (Bytes)", "model_size.png"),
        ("mean_latency_ms", "Latency (ms)", "latency.png"),
        ("dense_macs", "Dense MACs", "compute.png"),
        (
            "energy_joules_per_inference",
            "Estimated Energy (J/Inference)",
            "energy.png"
        ),
        ("speedup", "Inference Speedup", "speedup.png")
    ]

    for column, ylabel, filename in comparisons:

        plt.figure(figsize=(12, 6))

        plt.bar(df["model"], df[column])

        plt.xticks(rotation=60, ha="right")
        plt.ylabel(ylabel)
        plt.title(ylabel + " Comparison")
        plt.tight_layout()

        plt.savefig(
            output / filename,
            dpi=150
        )

        plt.close()

    plt.figure(figsize=(10, 7))

    plt.scatter(
        df["mean_latency_ms"],
        df["test_accuracy"] * 100
    )

    for _, row in df.iterrows():

        plt.annotate(
            row["model"],
            (
                row["mean_latency_ms"],
                row["test_accuracy"] * 100
            ),
            fontsize=7
        )

    plt.xlabel("Mean Latency (ms)")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Accuracy vs Inference Latency")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output / "accuracy_latency_tradeoff.png",
        dpi=150
    )

    plt.close()

    print("\nFinal Efficiency Comparison:")

    print(df[[
        "model",
        "test_accuracy",
        "parameters",
        "model_size_bytes",
        "dense_macs",
        "mean_latency_ms",
        "energy_joules_per_inference",
        "speedup",
        "compression_ratio"
    ]].to_string(index=False))

    print("\nEfficiency comparison completed successfully.")


if __name__ == "__main__":
    main()