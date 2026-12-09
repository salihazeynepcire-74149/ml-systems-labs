import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.ao.quantization as quantization
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import TeacherCNN
from dataset import get_dataloaders


SEED = 42
WARMUP = 20
REPETITIONS = 200
BACKEND = "qnnpack"


def load_model():

    model = TeacherCNN()

    model.load_state_dict(
        torch.load(
            "checkpoints/teacher_baseline.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    return model.cpu().eval()


@torch.inference_mode()
def evaluate(model, loader):

    model.eval()

    criterion = nn.CrossEntropyLoss()

    correct = 0
    total = 0
    total_loss = 0.0

    for images, labels in loader:

        outputs = model(images)

        loss = criterion(outputs, labels)

        total_loss += loss.item() * labels.size(0)

        correct += (
            outputs.argmax(1) == labels
        ).sum().item()

        total += labels.size(0)

    return {
        "test_accuracy": correct / total,
        "test_loss": total_loss / total
    }


@torch.inference_mode()
def measure_latency(model, sample):

    model.eval()

    for _ in range(WARMUP):
        model(sample)

    timings = []

    for _ in range(REPETITIONS):

        start = time.perf_counter_ns()

        model(sample)

        end = time.perf_counter_ns()

        timings.append((end - start) / 1e6)

    return {
        "mean_latency_ms": float(np.mean(timings)),
        "median_latency_ms": float(np.median(timings)),
        "p95_latency_ms": float(np.percentile(timings, 95))
    }


def create_dynamic_model(model):

    return quantization.quantize_dynamic(
        copy.deepcopy(model),
        {nn.Linear},
        dtype=torch.qint8
    ).eval()


def main():

    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    torch.backends.quantized.engine = BACKEND

    output = Path("results/dynamic_quantization")
    output.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = Path("checkpoints/quantized")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    _, test_loader = get_dataloaders(
        batch_size=64,
        num_workers=0,
        seed=SEED
    )

    images, _ = next(iter(test_loader))

    sample = images[:1].contiguous()

    baseline = load_model()

    dynamic_model = create_dynamic_model(baseline)

    print("Quantization backend:", BACKEND)

    print("\nDynamic quantized model:")
    print(dynamic_model)

    experiments = [
        (
            "FP32_Baseline",
            baseline,
            Path("checkpoints/teacher_baseline.pt")
        ),
        (
            "INT8_Dynamic",
            dynamic_model,
            checkpoint_dir / "teacher_dynamic_int8.pt"
        )
    ]

    torch.save(
        dynamic_model.state_dict(),
        experiments[1][2]
    )

    results = []

    for name, model, checkpoint in experiments:

        print(f"\nEvaluating: {name}", flush=True)

        accuracy = evaluate(model, test_loader)

        latency = measure_latency(model, sample)

        results.append({
            "model": name,
            "backend": (
                BACKEND
                if name == "INT8_Dynamic"
                else "FP32"
            ),
            "model_size_bytes": checkpoint.stat().st_size,
            **accuracy,
            **latency
        })

        print(
            f"Test accuracy: "
            f"{accuracy['test_accuracy'] * 100:.2f}%"
        )

        print(
            f"Mean latency: "
            f"{latency['mean_latency_ms']:.6f} ms"
        )

        print(
            f"Model size: "
            f"{checkpoint.stat().st_size / 1e6:.4f} MB"
        )

    df = pd.DataFrame(results)

    baseline_row = df.iloc[0]

    df["compression_ratio"] = (
        baseline_row["model_size_bytes"]
        / df["model_size_bytes"]
    )

    df["speedup"] = (
        baseline_row["mean_latency_ms"]
        / df["mean_latency_ms"]
    )

    df["accuracy_change_pp"] = (
        df["test_accuracy"]
        - baseline_row["test_accuracy"]
    ) * 100

    df.to_csv(
        output / "dynamic_comparison.csv",
        index=False
    )

    comparisons = [
        (
            "test_accuracy",
            "Test Accuracy (%)",
            "accuracy_comparison.png",
            100
        ),
        (
            "model_size_bytes",
            "Model Size (MB)",
            "size_comparison.png",
            1e-6
        ),
        (
            "mean_latency_ms",
            "Mean Latency (ms)",
            "latency_comparison.png",
            1
        )
    ]

    for column, ylabel, filename, factor in comparisons:

        plt.figure(figsize=(7, 5))

        plt.bar(
            df["model"],
            df[column] * factor
        )

        plt.ylabel(ylabel)
        plt.title("Dynamic Quantization Comparison")
        plt.tight_layout()

        plt.savefig(
            output / filename,
            dpi=150
        )

        plt.close()

    print("\nFinal Dynamic Quantization Results:")
    print(df.to_string(index=False))

    print("\nDynamic quantization completed successfully.")


if __name__ == "__main__":
    main()