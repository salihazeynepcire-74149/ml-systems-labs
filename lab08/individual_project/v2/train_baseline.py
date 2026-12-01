import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


SEED = 42
EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 0.001

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"


class FinanceMLP(nn.Module):

    def __init__(self, input_features, num_classes):

        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_features, 128),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(64, num_classes)
        )

    def forward(self, x):

        return self.network(x)


def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)


def create_loader(x, y, shuffle=False):

    dataset = TensorDataset(
        torch.from_numpy(x).float(),
        torch.from_numpy(y).long()
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator,
        num_workers=0
    )


def train_epoch(model, loader, optimizer, criterion):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for features, labels in loader:

        optimizer.zero_grad()

        outputs = model(features)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        correct += (
            outputs.argmax(1) == labels
        ).sum().item()

        total += labels.size(0)

    return total_loss / total, correct / total


@torch.inference_mode()
def evaluate(model, loader, criterion):

    model.eval()

    total_loss = 0.0
    predictions = []
    targets = []

    for features, labels in loader:

        outputs = model(features)

        loss = criterion(outputs, labels)

        total_loss += loss.item() * labels.size(0)

        predictions.extend(
            outputs.argmax(1).tolist()
        )

        targets.extend(labels.tolist())

    return {
        "loss": total_loss / len(targets),
        "accuracy": accuracy_score(
            targets,
            predictions
        ),
        "predictions": predictions,
        "targets": targets
    }


@torch.inference_mode()
def benchmark_latency(model, sample):

    model.eval()

    for _ in range(50):

        model(sample)

    timings = []

    for _ in range(1000):

        start = time.perf_counter_ns()

        model(sample)

        end = time.perf_counter_ns()

        timings.append(
            (end - start) / 1e6
        )

    return {
        "mean_latency_ms": float(np.mean(timings)),
        "median_latency_ms": float(np.median(timings)),
        "p95_latency_ms": float(
            np.percentile(timings, 95)
        ),
        "p99_latency_ms": float(
            np.percentile(timings, 99)
        )
    }


def main():

    set_seed()

    RESULTS.mkdir(parents=True, exist_ok=True)
    CHECKPOINTS.mkdir(parents=True, exist_ok=True)

    data = np.load(
        DATA / "processed_dataset.npz"
    )

    with open(
        RESULTS / "data_metadata.json"
    ) as file:

        metadata = json.load(file)

    input_features = metadata["input_features"]
    classes = metadata["classes"]
    num_classes = len(classes)

    train_loader = create_loader(
        data["X_train"],
        data["y_train"],
        shuffle=True
    )

    validation_loader = create_loader(
        data["X_val"],
        data["y_val"]
    )

    test_loader = create_loader(
        data["X_test"],
        data["y_test"]
    )

    model = FinanceMLP(
        input_features,
        num_classes
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=1e-4
    )

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("AI-Based Personal Finance Assistant")
    print("Model: FinanceMLP")
    print("Input features:", input_features)
    print("Number of classes:", num_classes)
    print("Parameters:", parameters)
    print("Device: CPU")

    history = []

    best_validation_loss = float("inf")
    best_state = None
    best_epoch = 0

    training_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):

        train_loss, train_accuracy = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion
        )

        validation = evaluate(
            model,
            validation_loader,
            criterion
        )

        if validation["loss"] < best_validation_loss:

            best_validation_loss = validation["loss"]

            best_state = copy.deepcopy(
                model.state_dict()
            )

            best_epoch = epoch

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "validation_loss": validation["loss"],
            "validation_accuracy": validation["accuracy"]
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train loss: {train_loss:.4f} | "
            f"Train accuracy: {train_accuracy:.4f} | "
            f"Val loss: {validation['loss']:.4f} | "
            f"Val accuracy: {validation['accuracy']:.4f}",
            flush=True
        )

    training_duration = (
        time.perf_counter() - training_start
    )

    model.load_state_dict(best_state)

    model.eval()

    checkpoint = CHECKPOINTS / "finance_baseline.pt"

    torch.save({
        "model_state_dict": model.state_dict(),
        "input_features": input_features,
        "num_classes": num_classes,
        "classes": classes,
        "best_epoch": best_epoch
    }, checkpoint)

    validation = evaluate(
        model,
        validation_loader,
        criterion
    )

    test = evaluate(
        model,
        test_loader,
        criterion
    )

    targets = test["targets"]
    predictions = test["predictions"]

    sample = torch.from_numpy(
        data["X_test"][:1]
    ).float()

    latency = benchmark_latency(
        model,
        sample
    )

    size_bytes = checkpoint.stat().st_size

    majority_class = int(
        np.bincount(data["y_train"]).argmax()
    )

    majority_accuracy = float(
        np.mean(data["y_test"] == majority_class)
    )

    metrics = {
        "project": "AI-Based Personal Finance Assistant",
        "student": "Saliha Zeynep Cire",
        "student_id": "74149",
        "model": "FinanceMLP",
        "precision_format": "FP32",
        "dataset": metadata["dataset"],
        "synthetic_data": True,
        "experiment_version": "v2",
"feature_method": "Character-level TF-IDF",
"amount_available": False,
"date_available": False,
        "parameters": parameters,
        "input_features": input_features,
        "number_of_classes": num_classes,
        "epochs": EPOCHS,
        "best_epoch": best_epoch,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "seed": SEED,
        "device": "CPU",
        "cpu_threads": 4,
        "validation_accuracy": validation["accuracy"],
        "test_accuracy": test["accuracy"],
        "test_loss": test["loss"],
        "majority_baseline_accuracy": majority_accuracy,
        "macro_f1": f1_score(
            targets, predictions,
            average="macro",
            zero_division=0
        ),
        "weighted_f1": f1_score(
            targets, predictions,
            average="weighted",
            zero_division=0
        ),
        "macro_precision": precision_score(
            targets, predictions,
            average="macro",
            zero_division=0
        ),
        "macro_recall": recall_score(
            targets, predictions,
            average="macro",
            zero_division=0
        ),
        "training_duration_seconds": training_duration,
        "model_size_bytes": size_bytes,
        "model_size_mb": size_bytes / 1e6,
        "latency_scope": "Model-only inference",
        **latency,
        "accuracy_target": 0.90,
        "latency_target_ms": 50,
        "size_target_mb": 5,
        "accuracy_target_met": bool(
            test["accuracy"] >= 0.90
        ),
        "latency_target_met": bool(
            latency["mean_latency_ms"] <= 50
        ),
        "size_target_met": bool(
            size_bytes <= 5_000_000
        )
    }

    with open(
        RESULTS / "metrics.json", "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    df = pd.DataFrame(history)

    df.to_csv(
        RESULTS / "training_history.csv",
        index=False
    )

    report = classification_report(
        targets,
        predictions,
        labels=list(range(num_classes)),
        target_names=classes,
        zero_division=0,
        output_dict=True
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULTS / "classification_report.csv"
    )

    pd.DataFrame({
        "actual": [classes[i] for i in targets],
        "predicted": [classes[i] for i in predictions]
    }).to_csv(
        RESULTS / "test_predictions.csv",
        index=False
    )

    matrix = confusion_matrix(
        targets,
        predictions,
        labels=list(range(num_classes))
    )

    pd.DataFrame(
        matrix,
        index=classes,
        columns=classes
    ).to_csv(
        RESULTS / "confusion_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(11, 9))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=classes
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45
    )

    ax.set_title("Finance MLP Confusion Matrix")

    plt.tight_layout()

    plt.savefig(
        RESULTS / "confusion_matrix.png",
        dpi=150
    )

    plt.close()

    plt.figure(figsize=(9, 5))

    plt.plot(
        df["epoch"],
        df["train_loss"],
        label="Training"
    )

    plt.plot(
        df["epoch"],
        df["validation_loss"],
        label="Validation"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("Finance MLP Training Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "loss_curve.png",
        dpi=150
    )

    plt.close()

    plt.figure(figsize=(9, 5))

    plt.plot(
        df["epoch"],
        df["train_accuracy"] * 100,
        label="Training"
    )

    plt.plot(
        df["epoch"],
        df["validation_accuracy"] * 100,
        label="Validation"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Finance MLP Training Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS / "accuracy_curve.png",
        dpi=150
    )

    plt.close()

    print("\nFinal Baseline Metrics:")

    print(json.dumps(metrics, indent=4))

    print("\nIndividual project baseline completed.")


if __name__ == "__main__":
    main()