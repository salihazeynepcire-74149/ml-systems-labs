import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import TeacherCNN, count_parameters
from dataset import get_dataloaders


WARMUP = 20
REPETITIONS = 200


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


def calculate_storage(model):

    dense_bytes = 0
    csr_bytes = 0
    hybrid_bytes = 0
    total_weights = 0
    zero_weights = 0

    for name, tensor in model.state_dict().items():

        tensor = tensor.detach().cpu()

        size = tensor.numel() * tensor.element_size()

        dense_bytes += size

        if name.endswith("weight") and tensor.ndim >= 2:

            matrix = tensor.reshape(tensor.shape[0], -1)

            csr = matrix.to_sparse_csr()

            sparse_size = sum(
                item.numel() * item.element_size()
                for item in [
                    csr.values(),
                    csr.col_indices(),
                    csr.crow_indices()
                ]
            )

            csr_bytes += sparse_size
            hybrid_bytes += min(size, sparse_size)

            total_weights += tensor.numel()

            zero_weights += (
                tensor == 0
            ).sum().item()

        else:
            csr_bytes += size
            hybrid_bytes += size

    return {
        "dense_storage_bytes": dense_bytes,
        "csr_storage_bytes": csr_bytes,
        "hybrid_storage_bytes": hybrid_bytes,
        "weight_sparsity": zero_weights / total_weights
    }


def main():

    torch.manual_seed(42)
    torch.set_num_threads(4)

    output = Path("results/storage_latency")
    output.mkdir(parents=True, exist_ok=True)

    _, test_loader = get_dataloaders()

    images, _ = next(iter(test_loader))

    sample = images[:1].contiguous()

    models = [
        (
            "baseline",
            (32, 64, 128),
            Path("checkpoints/teacher_baseline.pt")
        )
    ]

    for method in ["global", "layerwise"]:
        for amount in [0, 25, 50, 75, 90, 95]:

            name = f"{method}_{amount}"

            models.append((
                name,
                (32, 64, 128),
                Path(
                    f"checkpoints/unstructured_pruning/{name}.pt"
                )
            ))

    structured = pd.read_csv(
        "results/structured_pruning/structured_comparison.csv"
    )

    for _, row in structured.iterrows():

        name = row["experiment"]

        channels = (
            int(row["channels_1"]),
            int(row["channels_2"]),
            int(row["channels_3"])
        )

        models.append((
            name,
            channels,
            Path(
                f"checkpoints/structured_pruning/{name}.pt"
            )
        ))

    results = []

    for name, channels, checkpoint in models:

        model = TeacherCNN(channels=channels)

        model.load_state_dict(
            torch.load(
                checkpoint,
                map_location="cpu",
                weights_only=True
            )
        )

        storage = calculate_storage(model)

        latency = measure_latency(model, sample)

        results.append({
            "model": name,
            "parameters": count_parameters(model),
            "checkpoint_size_bytes": checkpoint.stat().st_size,
            **storage,
            **latency
        })

        print(
            f"{name} | "
            f"Latency: {latency['mean_latency_ms']:.4f} ms | "
            f"Dense: {storage['dense_storage_bytes']} bytes | "
            f"CSR: {storage['csr_storage_bytes']} bytes",
            flush=True
        )

    df = pd.DataFrame(results)

    baseline_latency = df.loc[
        df["model"] == "baseline",
        "mean_latency_ms"
    ].iloc[0]

    df["speedup"] = (
        baseline_latency / df["mean_latency_ms"]
    )

    df.to_csv(
        output / "storage_latency_comparison.csv",
        index=False
    )

    plt.figure(figsize=(12, 6))

    plt.bar(
        df["model"],
        df["mean_latency_ms"]
    )

    plt.xticks(rotation=60, ha="right")
    plt.ylabel("Mean Inference Latency (ms)")
    plt.title("Model Inference Latency Comparison")
    plt.tight_layout()

    plt.savefig(
        output / "latency_comparison.png",
        dpi=150
    )

    plt.close()

    x = np.arange(len(df))

    plt.figure(figsize=(13, 6))

    plt.bar(
        x - 0.25,
        df["dense_storage_bytes"] / 1e6,
        width=0.25,
        label="Dense"
    )

    plt.bar(
        x,
        df["csr_storage_bytes"] / 1e6,
        width=0.25,
        label="CSR"
    )

    plt.bar(
        x + 0.25,
        df["hybrid_storage_bytes"] / 1e6,
        width=0.25,
        label="Hybrid"
    )

    plt.xticks(x, df["model"], rotation=60, ha="right")
    plt.ylabel("Storage (MB)")
    plt.title("Dense vs CSR Storage")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output / "storage_comparison.png",
        dpi=150
    )

    plt.close()

    print("\nFinal Storage and Latency Comparison:")
    print(df.to_string(index=False))

    print("\nStorage and latency study completed successfully.")


if __name__ == "__main__":
    main()