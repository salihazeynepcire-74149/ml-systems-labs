from pathlib import Path

import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import TeacherCNN, StudentCNN
from dataset import get_dataloaders

from dynamic_quantization import (
    load_model,
    evaluate,
    measure_latency,
    create_dynamic_model
)

from static_quantization import (
    create_static_model,
    get_calibration_loader
)


SEED = 42
BACKEND = "qnnpack"


def load_checkpoint(model, path):

    model.load_state_dict(
        torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )
    )

    return model.cpu().eval()


def main():

    torch.manual_seed(SEED)
    torch.set_num_threads(4)

    torch.backends.quantized.engine = BACKEND

    output = Path("results/combined_optimization")
    output.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = Path("checkpoints/quantized")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    train_loader, test_loader = get_dataloaders(
        batch_size=64,
        num_workers=0,
        seed=SEED
    )

    calibration_loader, indices = get_calibration_loader(
        train_loader.dataset
    )

    pd.DataFrame({
        "training_sample_index": indices
    }).to_csv(
        output / "calibration_indices.csv",
        index=False
    )

    images, _ = next(iter(test_loader))

    sample = images[:1].contiguous()

    baseline = load_model()

    pruned = load_checkpoint(
        TeacherCNN(channels=(16, 32, 64)),
        "checkpoints/structured_50.pt"
    )

    student_plain = load_checkpoint(
        StudentCNN(),
        "checkpoints/student_plain.pt"
    )

    distilled = load_checkpoint(
        StudentCNN(),
        "checkpoints/student_distilled.pt"
    )

    experiments = []

    def add_experiment(name, model, path, method):

        experiments.append({
            "name": name,
            "model": model,
            "path": Path(path),
            "method": method
        })

    def add_quantized(name, model, method):

        checkpoint = checkpoint_dir / f"{name}.pt"

        torch.save(
            model.state_dict(),
            checkpoint
        )

        add_experiment(
            name,
            model,
            checkpoint,
            method
        )

    add_experiment(
        "Baseline_FP32",
        baseline,
        "checkpoints/teacher_baseline.pt",
        "FP32"
    )

    add_experiment(
        "Pruned_FP32",
        pruned,
        "checkpoints/structured_50.pt",
        "Structured Pruning"
    )

    add_experiment(
        "Student_FP32",
        student_plain,
        "checkpoints/student_plain.pt",
        "Compact Architecture"
    )

    add_experiment(
        "Distilled_FP32",
        distilled,
        "checkpoints/student_distilled.pt",
        "Knowledge Distillation"
    )

    add_quantized(
        "Baseline_Dynamic_INT8",
        create_dynamic_model(baseline),
        "Dynamic Quantization"
    )

    add_quantized(
        "Baseline_Static_INT8",
        create_static_model(
            baseline,
            calibration_loader
        ),
        "Static Quantization"
    )

    add_quantized(
        "Pruned_Dynamic_INT8",
        create_dynamic_model(pruned),
        "Pruning + Dynamic Quantization"
    )

    add_quantized(
        "Pruned_Static_INT8",
        create_static_model(
            pruned,
            calibration_loader
        ),
        "Pruning + Static Quantization"
    )

    add_quantized(
        "Distilled_Dynamic_INT8",
        create_dynamic_model(distilled),
        "Distillation + Dynamic Quantization"
    )

    add_quantized(
        "Student_Dynamic_INT8",
        create_dynamic_model(student_plain),
        "Compact Architecture + Dynamic Quantization"
    )

    results = []

    for experiment in experiments:

        name = experiment["name"]
        model = experiment["model"]
        checkpoint = experiment["path"]

        print(f"\nEvaluating: {name}", flush=True)

        accuracy = evaluate(
            model,
            test_loader
        )

        latency = measure_latency(
            model,
            sample
        )

        results.append({
            "model": name,
            "optimization": experiment["method"],
            "model_size_bytes": checkpoint.stat().st_size,
            **accuracy,
            **latency
        })

        pd.DataFrame(results).to_csv(
            output / "combined_comparison.csv",
            index=False
        )

        print(
            f"Test accuracy: "
            f"{accuracy['test_accuracy'] * 100:.2f}%"
        )

        print(
            f"Model size: "
            f"{checkpoint.stat().st_size / 1e6:.6f} MB"
        )

        print(
            f"Mean latency: "
            f"{latency['mean_latency_ms']:.6f} ms"
        )

        print(
            f"Median latency: "
            f"{latency['median_latency_ms']:.6f} ms",
            flush=True
        )

    df = pd.DataFrame(results)

    reference = df.iloc[0]

    df["model_size_mb"] = (
        df["model_size_bytes"] / 1e6
    )

    df["compression_ratio"] = (
        reference["model_size_bytes"]
        / df["model_size_bytes"]
    )

    df["mean_speedup"] = (
        reference["mean_latency_ms"]
        / df["mean_latency_ms"]
    )

    df["median_speedup"] = (
        reference["median_latency_ms"]
        / df["median_latency_ms"]
    )

    df["accuracy_change_pp"] = (
        df["test_accuracy"]
        - reference["test_accuracy"]
    ) * 100

    df["cpu_threads"] = 4
    df["batch_size"] = 1

    df.to_csv(
        output / "combined_comparison.csv",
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
            "model_size_mb",
            "Model Size (MB)",
            "size_comparison.png",
            1
        ),
        (
            "mean_latency_ms",
            "Mean Latency (ms)",
            "latency_comparison.png",
            1
        ),
        (
            "median_latency_ms",
            "Median Latency (ms)",
            "median_latency_comparison.png",
            1
        ),
        (
            "compression_ratio",
            "Compression Ratio",
            "compression_comparison.png",
            1
        ),
        (
            "mean_speedup",
            "Mean Speedup",
            "speedup_comparison.png",
            1
        )
    ]

    for column, ylabel, filename, factor in comparisons:

        plt.figure(figsize=(13, 6))

        plt.bar(
            df["model"],
            df[column] * factor
        )

        plt.xticks(
            rotation=45,
            ha="right"
        )

        plt.ylabel(ylabel)

        plt.title(
            "Combined Model Optimization"
        )

        plt.tight_layout()

        plt.savefig(
            output / filename,
            dpi=150
        )

        plt.close()

    tradeoffs = [
        (
            "mean_latency_ms",
            "Mean Latency (ms)",
            "accuracy_latency_tradeoff.png"
        ),
        (
            "model_size_mb",
            "Model Size (MB)",
            "accuracy_size_tradeoff.png"
        )
    ]

    for column, xlabel, filename in tradeoffs:

        plt.figure(figsize=(12, 8))

        plt.scatter(
            df[column],
            df["test_accuracy"] * 100
        )

        for _, row in df.iterrows():

            plt.annotate(
                row["model"],
                (
                    row[column],
                    row["test_accuracy"] * 100
                ),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8
            )

        plt.xlabel(xlabel)
        plt.ylabel("Test Accuracy (%)")
        plt.title("Accuracy and Efficiency Trade-off")
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(
            output / filename,
            dpi=150
        )

        plt.close()

    print("\nFinal Combined Optimization Results:")

    print(df[[
        "model",
        "test_accuracy",
        "model_size_mb",
        "mean_latency_ms",
        "median_latency_ms",
        "compression_ratio",
        "mean_speedup",
        "median_speedup",
        "accuracy_change_pp"
    ]].to_string(index=False))

    print("\nCombined optimization completed successfully.")


if __name__ == "__main__":
    main()