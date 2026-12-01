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

from models import TeacherCNN, count_parameters
from dataset import get_dataloaders


SEED = 42
EPOCHS = 10
BATCH_SIZE = 64
LEARNING_RATE = 0.001
DEVICE = torch.device("cpu")


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def train_epoch(model, loader, optimizer, criterion):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += labels.size(0)

    return total_loss / total, correct / total


def main():
    set_seed(SEED)
    torch.set_num_threads(4)

    output = Path("results/baseline")
    output.mkdir(parents=True, exist_ok=True)

    Path("checkpoints").mkdir(exist_ok=True)

    train_loader, test_loader = get_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=0,
        seed=SEED
    )

    model = TeacherCNN().to(DEVICE)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = nn.CrossEntropyLoss()

    history = []

    print("Training Teacher CNN")
    print("Device:", DEVICE)
    print("Parameters:", count_parameters(model))
    print("Epochs:", EPOCHS)

    start = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        epoch_start = time.perf_counter()

        train_loss, train_acc = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion
        )

        duration = time.perf_counter() - epoch_start

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "duration_seconds": duration
        })

        print(
            f"Epoch {epoch}/{EPOCHS} | "
            f"Loss: {train_loss:.4f} | "
            f"Accuracy: {train_acc:.4f} | "
            f"Time: {duration:.2f}s",
            flush=True
        )

    training_time = time.perf_counter() - start

    test_loss, test_acc = evaluate(
        model,
        test_loader,
        criterion
    )

    checkpoint = Path("checkpoints/teacher_baseline.pt")

    torch.save(model.state_dict(), checkpoint)

    metrics = {
        "model": "TeacherCNN",
        "dataset": "FashionMNIST",
        "parameters": count_parameters(model),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "optimizer": "Adam",
        "seed": SEED,
        "device": str(DEVICE),
        "cpu_threads": 4,
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "training_duration_seconds": training_time,
        "model_size_bytes": checkpoint.stat().st_size
    }

    with open(output / "metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    df = pd.DataFrame(history)

    df.to_csv(
        output / "training_history.csv",
        index=False
    )

    plt.figure(figsize=(8, 5))
    plt.plot(
        df["epoch"],
        df["train_loss"],
        marker="o"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Training Loss")
    plt.title("Teacher CNN Training Loss")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output / "loss_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        df["epoch"],
        df["train_accuracy"] * 100,
        marker="o"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Training Accuracy (%)")
    plt.title("Teacher CNN Training Accuracy")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output / "accuracy_curve.png", dpi=150)
    plt.close()

    print("\nBaseline Results:")
    print(json.dumps(metrics, indent=4))

    print("\nBaseline training completed successfully.")


if __name__ == "__main__":
    main()