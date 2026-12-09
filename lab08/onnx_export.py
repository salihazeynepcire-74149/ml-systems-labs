import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import onnx
import onnxruntime as ort

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import get_dataloaders
from dynamic_quantization import load_model


SEED = 42
WARMUP = 20
REPETITIONS = 200
TOLERANCE = 1e-4


def benchmark(function):

    for _ in range(WARMUP):
        function()

    timings = []

    for _ in range(REPETITIONS):

        start = time.perf_counter_ns()

        function()

        end = time.perf_counter_ns()

        timings.append((end - start) / 1e6)

    return {
        "mean_latency_ms": float(np.mean(timings)),
        "median_latency_ms": float(np.median(timings)),
        "p95_latency_ms": float(np.percentile(timings, 95)),
        "p99_latency_ms": float(np.percentile(timings, 99))
    }


def main():

    torch.manual_seed(SEED)
    torch.set_num_threads(1)

    output = Path("results/onnx_export")
    output.mkdir(parents=True, exist_ok=True)

    export_dir = Path("checkpoints/onnx")
    export_dir.mkdir(parents=True, exist_ok=True)

    model = load_model()

    _, test_loader = get_dataloaders(
        batch_size=64,
        num_workers=0,
        seed=SEED
    )

    images, _ = next(iter(test_loader))

    sample = images[:1].contiguous()

    onnx_path = export_dir / "teacher_baseline.onnx"

    print("Exporting model to ONNX...")

    torch.onnx.export(
        model,
        sample,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "logits": {0: "batch_size"}
        },
        do_constant_folding=True,
        dynamo=False
    )

    onnx_model = onnx.load(str(onnx_path))

    onnx.checker.check_model(onnx_model)

    print("ONNX model validation successful.")

    options = ort.SessionOptions()

    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    print("ONNX Runtime providers:", session.get_providers())

    input_name = session.get_inputs()[0].name

    max_difference = 0.0
    sum_absolute_error = 0.0
    output_elements = 0

    pytorch_correct = 0
    onnx_correct = 0
    agreement = 0
    total = 0

    print("\nValidating predictions on the test dataset...")

    with torch.inference_mode():

        for images, labels in test_loader:

            pytorch_output = model(images).numpy()

            onnx_output = session.run(
                None,
                {input_name: images.numpy()}
            )[0]

            difference = np.abs(
                pytorch_output - onnx_output
            )

            max_difference = max(
                max_difference,
                float(difference.max())
            )

            sum_absolute_error += float(
                difference.sum(dtype=np.float64)
            )

            output_elements += difference.size

            pytorch_predictions = pytorch_output.argmax(axis=1)

            onnx_predictions = onnx_output.argmax(axis=1)

            targets = labels.numpy()

            pytorch_correct += int(
                (pytorch_predictions == targets).sum()
            )

            onnx_correct += int(
                (onnx_predictions == targets).sum()
            )

            agreement += int(
                (pytorch_predictions == onnx_predictions).sum()
            )

            total += len(targets)

    validation = {
        "test_samples": total,
        "pytorch_accuracy": pytorch_correct / total,
        "onnx_accuracy": onnx_correct / total,
        "prediction_agreement": agreement / total,
        "maximum_absolute_difference": max_difference,
        "mean_absolute_difference": (
            sum_absolute_error / output_elements
        ),
        "tolerance": TOLERANCE,
        "validation_passed": max_difference <= TOLERANCE,
        "opset_version": 17,
        "execution_provider": "CPUExecutionProvider"
    }

    with open(output / "validation.json", "w") as file:
        json.dump(validation, file, indent=4)

    print("\nNumerical Validation:")
    print(json.dumps(validation, indent=4))

    sample_numpy = sample.numpy()

    print("\nBenchmarking inference latency...")

    with torch.inference_mode():

        pytorch_latency = benchmark(
            lambda: model(sample)
        )

        onnx_latency = benchmark(
            lambda: session.run(
                None,
                {input_name: sample_numpy}
            )
        )

    results = [
        {
            "runtime": "PyTorch",
            "test_accuracy": pytorch_correct / total,
            "model_size_bytes": Path(
                "checkpoints/teacher_baseline.pt"
            ).stat().st_size,
            **pytorch_latency
        },
        {
            "runtime": "ONNX Runtime",
            "test_accuracy": onnx_correct / total,
            "model_size_bytes": onnx_path.stat().st_size,
            **onnx_latency
        }
    ]

    df = pd.DataFrame(results)

    df["speedup"] = (
        df.iloc[0]["mean_latency_ms"]
        / df["mean_latency_ms"]
    )

    df["cpu_threads"] = 1
    df["warmup_iterations"] = WARMUP
    df["measured_iterations"] = REPETITIONS
    df["batch_size"] = 1

    df.to_csv(
        output / "onnx_comparison.csv",
        index=False
    )

    for column, ylabel, filename, factor in [
        (
            "mean_latency_ms",
            "Mean Latency (ms)",
            "latency_comparison.png",
            1
        ),
        (
            "model_size_bytes",
            "Model Size (MB)",
            "size_comparison.png",
            1e-6
        ),
        (
            "test_accuracy",
            "Test Accuracy (%)",
            "accuracy_comparison.png",
            100
        )
    ]:

        plt.figure(figsize=(7, 5))

        plt.bar(
            df["runtime"],
            df[column] * factor
        )

        plt.ylabel(ylabel)
        plt.title("PyTorch vs ONNX Runtime")
        plt.tight_layout()

        plt.savefig(
            output / filename,
            dpi=150
        )

        plt.close()

    print("\nFinal ONNX Comparison:")
    print(df.to_string(index=False))

    print("\nExported model:", onnx_path)

    if validation["validation_passed"]:

        print("\nONNX export and validation completed successfully.")

    else:

        print("\nWARNING: Numerical tolerance was exceeded.")


if __name__ == "__main__":
    main()