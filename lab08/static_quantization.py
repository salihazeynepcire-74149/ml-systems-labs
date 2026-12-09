import copy
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.ao.quantization as quantization

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, Subset
from dataset import get_dataloaders

from dynamic_quantization import (
    load_model,
    evaluate,
    measure_latency
)


SEED = 42
CALIBRATION_SAMPLES = 500
BACKEND = "qnnpack"


class StaticQuantizedCNN(nn.Module):

    def __init__(self, model):

        super().__init__()

        self.quant = quantization.QuantStub()

        self.features = copy.deepcopy(model.features)

        self.classifier = copy.deepcopy(model.classifier)

        self.dequant = quantization.DeQuantStub()

    def forward(self, x):

        x = self.quant(x)

        x = self.features(x)

        x = self.classifier(x)

        x = self.dequant(x)

        return x

    def fuse_model(self):

        quantization.fuse_modules(
            self.features,
            [
                ["0", "1"],
                ["3", "4"],
                ["6", "7"]
            ],
            inplace=True
        )

        quantization.fuse_modules(
            self.classifier,
            [
                ["1", "2"]
            ],
            inplace=True
        )


def get_calibration_loader(train_dataset):

    generator = torch.Generator()
    generator.manual_seed(SEED)

    indices = torch.randperm(
        len(train_dataset),
        generator=generator
    )[:CALIBRATION_SAMPLES].tolist()

    subset = Subset(
        train_dataset,
        indices
    )

    loader = DataLoader(
        subset,
        batch_size=50,
        shuffle=False,
        num_workers=0
    )

    return loader, indices


def create_static_model(model, calibration_loader):

    wrapped = StaticQuantizedCNN(model)

    wrapped.eval()

    wrapped.fuse_model()

    wrapped.qconfig = quantization.get_default_qconfig(
        BACKEND
    )

    quantization.prepare(
        wrapped,
        inplace=True
    )

    print("\nCalibration started...")

    processed = 0

    with torch.inference_mode():

        for images, _ in calibration_loader:

            wrapped(images)

            processed += images.size(0)

    print("Calibration samples processed:", processed)

    quantization.convert(
        wrapped,
        inplace=True
    )

    return wrapped.eval()


def main():

    torch.manual_seed(SEED)

    torch.set_num_threads(4)

    torch.backends.quantized.engine = BACKEND

    output = Path("results/static_quantization")

    output.mkdir(
        parents=True,
        exist_ok=True
    )

    checkpoint_dir = Path("checkpoints/quantized")

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    train_loader, test_loader = get_dataloaders(
        batch_size=64,
        num_workers=0,
        seed=SEED
    )

    calibration_loader, indices = (
        get_calibration_loader(
            train_loader.dataset
        )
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

    print("Quantization backend:", BACKEND)

    print("Calibration samples:", len(indices))

    static_model = create_static_model(
        baseline,
        calibration_loader
    )

    print("\nStatic quantized model:")

    print(static_model)

    static_checkpoint = (
        checkpoint_dir / "teacher_static_int8.pt"
    )

    torch.save(
        static_model.state_dict(),
        static_checkpoint
    )

    experiments = [
        (
            "FP32_Baseline",
            baseline,
            Path("checkpoints/teacher_baseline.pt")
        ),
        (
            "INT8_Static",
            static_model,
            static_checkpoint
        )
    ]

    results = []

    for name, model, checkpoint in experiments:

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
            "backend": (
                BACKEND
                if name == "INT8_Static"
                else "FP32"
            ),
            "calibration_samples": (
                CALIBRATION_SAMPLES
                if name == "INT8_Static"
                else 0
            ),
            "model_size_bytes": (
                checkpoint.stat().st_size
            ),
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
        output / "static_comparison.csv",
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

        plt.title("Static Quantization Comparison")

        plt.tight_layout()

        plt.savefig(
            output / filename,
            dpi=150
        )

        plt.close()

    print("\nFinal Static Quantization Results:")

    print(df.to_string(index=False))

    print("\nStatic quantization completed successfully.")


if __name__ == "__main__":

    main()