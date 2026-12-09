from pathlib import Path
import json
import time
import platform

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from torch import nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
from tqdm import tqdm

from data_pipeline import get_dataloaders
from model import build_model, count_parameters


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
CHECKPOINT_PATH = (
    BASE_DIR / "checkpoints" / "heritage_baseline.pt"
)

SEED = 42
WARMUP = 30
REPETITIONS = 200
CPU_THREADS = 4


def main():

    torch.manual_seed(SEED)
    torch.set_num_threads(CPU_THREADS)

    device = torch.device("cpu")

    _, _, test_loader, classes = get_dataloaders()

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["classes"] == classes

    model = build_model(
        num_classes=len(classes),
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    criterion = nn.CrossEntropyLoss(
        reduction="sum"
    )

    all_labels = []
    all_predictions = []

    top3_correct = 0
    total_loss = 0.0
    total = 0

    print("MIRAS AI - BASELINE EVALUATION")
    print("Device:", device)
    print("CPU threads:", CPU_THREADS)
    print("Best epoch:", checkpoint["epoch"])

    benchmark_samples = []

    with torch.inference_mode():

        for images, labels in tqdm(
            test_loader,
            desc="Evaluating test dataset"
        ):

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)
            top3 = outputs.topk(3, dim=1).indices

            top3_correct += (
                top3 == labels.unsqueeze(1)
            ).any(dim=1).sum().item()

            total_loss += criterion(
                outputs, labels
            ).item()

            total += labels.size(0)

            all_labels.extend(labels.tolist())
            all_predictions.extend(
                predictions.tolist()
            )

            for image in images:
                if len(benchmark_samples) < REPETITIONS:
                    benchmark_samples.append(
                        image.unsqueeze(0).clone()
                    )

    accuracy = accuracy_score(
        all_labels, all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(len(classes))),
        average="macro",
        zero_division=0
    )

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULTS_DIR / "classification_report.csv"
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(classes)))
    )

    pd.DataFrame(
        matrix,
        index=classes,
        columns=classes
    ).to_csv(
        RESULTS_DIR / "confusion_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(16, 14))

    ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=classes
    ).plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=90,
        colorbar=False
    )

    plt.title("Miras AI - Baseline Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "confusion_matrix.png",
        dpi=200
    )

    plt.close()

    print("\nRunning CPU latency benchmark...")

    latencies = []

    with torch.inference_mode():

        for i in range(WARMUP):
            model(
                benchmark_samples[
                    i % len(benchmark_samples)
                ]
            )

        for i in tqdm(
            range(REPETITIONS),
            desc="Latency benchmark"
        ):

            sample = benchmark_samples[
                i % len(benchmark_samples)
            ]

            start = time.perf_counter()

            model(sample)

            elapsed = (
                time.perf_counter() - start
            ) * 1000

            latencies.append(elapsed)

    pd.DataFrame({
        "latency_ms": latencies
    }).to_csv(
        RESULTS_DIR / "cpu_latency.csv",
        index=False
    )

    plt.figure(figsize=(9, 5))
    plt.hist(
        latencies,
        bins=25,
        edgecolor="black"
    )
    plt.xlabel("Inference latency (ms)")
    plt.ylabel("Frequency")
    plt.title("Miras AI - CPU Inference Latency")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "latency_distribution.png",
        dpi=200
    )

    plt.close()

    metrics = {
        "project": "Miras AI",
        "student_id": 74149,
        "architecture": "MobileNetV3-Small",
        "dataset": "Türkiye Tarihi Yerler TTY-20",
        "precision": "FP32",
        "parameters": count_parameters(model),
        "number_of_classes": len(classes),
        "test_samples": total,
        "best_epoch": checkpoint["epoch"],
        "validation_accuracy": (
            checkpoint["validation_accuracy"]
        ),
        "test_accuracy": float(accuracy),
        "test_accuracy_percent": float(
            accuracy * 100
        ),
        "test_top3_accuracy": top3_correct / total,
        "test_macro_f1": float(macro_f1),
        "test_loss": total_loss / total,
        "model_size_mb": (
            CHECKPOINT_PATH.stat().st_size / 1_000_000
        ),
        "latency_mean_ms": float(
            np.mean(latencies)
        ),
        "latency_p50_ms": float(
            np.percentile(latencies, 50)
        ),
        "latency_p95_ms": float(
            np.percentile(latencies, 95)
        ),
        "latency_p99_ms": float(
            np.percentile(latencies, 99)
        ),
        "benchmark_device": "CPU",
        "benchmark_batch_size": 1,
        "cpu_threads": CPU_THREADS,
        "warmup_iterations": WARMUP,
        "benchmark_repetitions": REPETITIONS,
        "preprocessing_included_in_latency": False,
        "platform": platform.platform(),
        "pytorch_version": str(torch.__version__),
        "seed": SEED
    }

    for path in [
        BASE_DIR / "metrics.json",
        RESULTS_DIR / "baseline_metrics.json"
    ]:

        path.write_text(
            json.dumps(
                metrics,
                indent=4,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

    print("\nBASELINE EVALUATION COMPLETED")
    print(json.dumps(
        metrics,
        indent=4,
        ensure_ascii=False
    ))


if __name__ == "__main__":
    main()
