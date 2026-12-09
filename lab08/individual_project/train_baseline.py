from pathlib import Path
import random
import time
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch

from torch import nn
from sklearn.metrics import f1_score
from tqdm import tqdm

from data_pipeline import get_dataloaders
from model import build_model, get_device, count_parameters


BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
CHECKPOINT_DIR = BASE_DIR / "checkpoints"

RESULTS_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True)

SEED = 42
EPOCHS = 10
BATCH_SIZE = 32
BACKBONE_LR = 0.0001
CLASSIFIER_LR = 0.001

CHECKPOINT_PATH = CHECKPOINT_DIR / "heritage_baseline.pt"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run_epoch(model, loader, criterion, device,
              num_classes, optimizer=None):

    training = optimizer is not None

    model.train(training)

    total_loss = 0.0
    correct = 0
    total = 0

    all_labels = []
    all_predictions = []

    with torch.set_grad_enabled(training):

        progress = tqdm(
            loader,
            desc="Training" if training else "Validation",
            leave=False
        )

        for images, labels in progress:

            images = images.to(device)
            labels = labels.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if not torch.isfinite(loss).item():
                raise RuntimeError("Non-finite loss detected")

            if training:
                loss.backward()
                optimizer.step()

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(
                predictions.detach().cpu().tolist()
            )

            progress.set_postfix(
                loss=f"{total_loss / total:.4f}",
                accuracy=f"{100 * correct / total:.2f}%"
            )

    return {
        "loss": total_loss / total,
        "accuracy": correct / total,
        "macro_f1": f1_score(
            all_labels,
            all_predictions,
            labels=list(range(num_classes)),
            average="macro",
            zero_division=0
        )
    }


def save_plots(history):

    df = pd.DataFrame(history)

    plt.figure(figsize=(9, 5))
    plt.plot(
        df["epoch"], df["train_loss"],
        marker="o", label="Training Loss"
    )
    plt.plot(
        df["epoch"], df["validation_loss"],
        marker="o", label="Validation Loss"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Miras AI - Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        RESULTS_DIR / "training_loss.png",
        dpi=200
    )
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.plot(
        df["epoch"], df["train_accuracy"] * 100,
        marker="o", label="Training Accuracy"
    )
    plt.plot(
        df["epoch"], df["validation_accuracy"] * 100,
        marker="o", label="Validation Accuracy"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title("Miras AI - Training and Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        RESULTS_DIR / "training_accuracy.png",
        dpi=200
    )
    plt.close()


def main():

    set_seed(SEED)
    torch.set_num_threads(4)

    device = get_device()

    train_loader, val_loader, _, classes = (
        get_dataloaders(BATCH_SIZE)
    )

    num_classes = len(classes)

    model = build_model(
        num_classes=num_classes,
        pretrained=True
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam([
        {
            "params": model.features.parameters(),
            "lr": BACKBONE_LR
        },
        {
            "params": model.classifier.parameters(),
            "lr": CLASSIFIER_LR
        }
    ])

    history = []

    best_accuracy = -1.0
    best_epoch = 0
    best_macro_f1 = 0.0

    print("=" * 60)
    print("MIRAS AI - BASELINE TRAINING")
    print("=" * 60)
    print("Architecture: MobileNetV3-Small")
    print("Device:", device)
    print("Classes:", num_classes)
    print("Parameters:", count_parameters(model))
    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Epochs:", EPOCHS)
    print("Batch size:", BATCH_SIZE)
    print("=" * 60)

    training_start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):

        epoch_start = time.perf_counter()

        train_metrics = run_epoch(
            model,
            train_loader,
            criterion,
            device,
            num_classes,
            optimizer
        )

        val_metrics = run_epoch(
            model,
            val_loader,
            criterion,
            device,
            num_classes
        )

        duration = time.perf_counter() - epoch_start

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "train_macro_f1": train_metrics["macro_f1"],
            "validation_loss": val_metrics["loss"],
            "validation_accuracy": val_metrics["accuracy"],
            "validation_macro_f1": val_metrics["macro_f1"],
            "duration_seconds": duration
        }

        history.append(row)

        pd.DataFrame(history).to_csv(
            RESULTS_DIR / "training_history.csv",
            index=False
        )

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train Loss: {train_metrics['loss']:.4f} | "
            f"Train Acc: {train_metrics['accuracy'] * 100:.2f}% | "
            f"Val Loss: {val_metrics['loss']:.4f} | "
            f"Val Acc: {val_metrics['accuracy'] * 100:.2f}% | "
            f"Val F1: {val_metrics['macro_f1']:.4f} | "
            f"Time: {duration:.2f}s"
        )

        if val_metrics["accuracy"] > best_accuracy:

            best_accuracy = val_metrics["accuracy"]
            best_macro_f1 = val_metrics["macro_f1"]
            best_epoch = epoch

            state = {
                name: tensor.detach().cpu()
                for name, tensor in model.state_dict().items()
            }

            torch.save({
                "model_state_dict": state,
                "architecture": "MobileNetV3-Small",
                "classes": classes,
                "epoch": epoch,
                "validation_accuracy": best_accuracy,
                "validation_macro_f1": best_macro_f1
            }, CHECKPOINT_PATH)

            print("Best model saved.")

    total_duration = time.perf_counter() - training_start

    save_plots(history)

    summary = {
        "project": "Miras AI",
        "dataset": "Türkiye Tarihi Yerler TTY-20",
        "architecture": "MobileNetV3-Small",
        "pretrained_weights": "IMAGENET1K_V1",
        "device": str(device),
        "precision": "FP32",
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "backbone_learning_rate": BACKBONE_LR,
        "classifier_learning_rate": CLASSIFIER_LR,
        "loss_function": "CrossEntropyLoss",
        "number_of_classes": num_classes,
        "parameters": count_parameters(model),
        "training_samples": len(train_loader.dataset),
        "validation_samples": len(val_loader.dataset),
        "best_epoch": best_epoch,
        "best_validation_accuracy": best_accuracy,
        "best_validation_macro_f1": best_macro_f1,
        "training_duration_seconds": total_duration,
        "model_size_mb": (
            CHECKPOINT_PATH.stat().st_size / 1_000_000
        ),
        "checkpoint": "checkpoints/heritage_baseline.pt",
        "test_evaluation": "pending"
    }

    (RESULTS_DIR / "training_summary.json").write_text(
        json.dumps(summary, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("\n" + "=" * 60)
    print("BASELINE TRAINING COMPLETED")
    print("=" * 60)
    print(json.dumps(summary, indent=4, ensure_ascii=False))


if __name__ == "__main__":
    main()
