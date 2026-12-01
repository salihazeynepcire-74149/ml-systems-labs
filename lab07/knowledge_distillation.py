import json
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import TeacherCNN, StudentCNN, count_parameters
from dataset import get_dataloaders
from train_baseline import set_seed, evaluate


SEED = 42
EPOCHS = 10
BATCH_SIZE = 64
LEARNING_RATE = 0.001
TEMPERATURE = 4.0
ALPHA = 0.5


def train_student(model, teacher, loader, optimizer, distilled):

    model.train()
    teacher.eval()

    total_loss = 0.0
    total_ce = 0.0
    total_kd = 0.0
    correct = 0
    total = 0

    for images, labels in loader:

        optimizer.zero_grad()

        outputs = model(images)

        ce_loss = F.cross_entropy(outputs, labels)

        kd_loss = torch.zeros(())

        if distilled:

            with torch.no_grad():
                teacher_outputs = teacher(images)

            kd_loss = F.kl_div(
                F.log_softmax(
                    outputs / TEMPERATURE,
                    dim=1
                ),
                F.softmax(
                    teacher_outputs / TEMPERATURE,
                    dim=1
                ),
                reduction="batchmean"
            ) * TEMPERATURE ** 2

            loss = (
                ALPHA * ce_loss
                + (1 - ALPHA) * kd_loss
            )

        else:
            loss = ce_loss

        loss.backward()
        optimizer.step()

        batch = labels.size(0)

        total_loss += loss.item() * batch
        total_ce += ce_loss.item() * batch
        total_kd += kd_loss.item() * batch

        correct += (
            outputs.argmax(1) == labels
        ).sum().item()

        total += batch

    return {
        "train_loss": total_loss / total,
        "ce_loss": total_ce / total,
        "kd_loss": total_kd / total,
        "train_accuracy": correct / total
    }


def main():

    set_seed(SEED)
    torch.set_num_threads(4)

    output = Path("results/knowledge_distillation")
    output.mkdir(parents=True, exist_ok=True)

    teacher = TeacherCNN()

    teacher.load_state_dict(
        torch.load(
            "checkpoints/teacher_baseline.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    teacher.eval()

    for parameter in teacher.parameters():
        parameter.requires_grad_(False)

    criterion = nn.CrossEntropyLoss()

    results = []
    histories = []

    for distilled in [False, True]:

        set_seed(SEED)

        name = (
            "student_distilled"
            if distilled
            else "student_plain"
        )

        train_loader, test_loader = get_dataloaders(
            batch_size=BATCH_SIZE,
            num_workers=0,
            seed=SEED
        )

        model = StudentCNN()

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE
        )

        print(f"\nTraining: {name}")
        print("Parameters:", count_parameters(model))

        start = time.perf_counter()

        for epoch in range(1, EPOCHS + 1):

            epoch_start = time.perf_counter()

            metrics = train_student(
                model,
                teacher,
                train_loader,
                optimizer,
                distilled
            )

            duration = time.perf_counter() - epoch_start

            histories.append({
                "experiment": name,
                "epoch": epoch,
                **metrics,
                "duration_seconds": duration
            })

            print(
                f"Epoch {epoch}/{EPOCHS} | "
                f"Loss: {metrics['train_loss']:.4f} | "
                f"Accuracy: {metrics['train_accuracy']:.4f} | "
                f"Time: {duration:.2f}s",
                flush=True
            )

        training_time = time.perf_counter() - start

        test_loss, test_accuracy = evaluate(
            model,
            test_loader,
            criterion
        )

        checkpoint = Path(
            f"checkpoints/{name}.pt"
        )

        torch.save(
            model.state_dict(),
            checkpoint
        )

        metrics = {
            "model": name,
            "parameters": count_parameters(model),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "seed": SEED,
            "distillation": distilled,
            "temperature": TEMPERATURE if distilled else None,
            "alpha": ALPHA if distilled else None,
            "test_accuracy": test_accuracy,
            "test_loss": test_loss,
            "training_duration_seconds": training_time,
            "model_size_bytes": checkpoint.stat().st_size
        }

        results.append(metrics)

        with open(output / f"{name}_metrics.json", "w") as file:
            json.dump(metrics, file, indent=4)

        pd.DataFrame(results).to_csv(
            output / "student_comparison.csv",
            index=False
        )

        pd.DataFrame(histories).to_csv(
            output / "training_history.csv",
            index=False
        )

        print(json.dumps(metrics, indent=4))

    df = pd.DataFrame(histories)

    for metric, filename, ylabel in [
        ("train_loss", "training_loss.png", "Training Loss"),
        ("ce_loss", "ce_loss.png", "Cross Entropy Loss"),
        ("train_accuracy", "training_accuracy.png", "Training Accuracy")
    ]:

        plt.figure(figsize=(8, 5))

        for name in df["experiment"].unique():

            subset = df[df["experiment"] == name]

            plt.plot(
                subset["epoch"],
                subset[metric],
                marker="o",
                label=name
            )

        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.title(f"Student Model Comparison: {ylabel}")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()

        plt.savefig(output / filename, dpi=150)

        plt.close()

    comparison = pd.DataFrame(results)

    plt.figure(figsize=(7, 5))

    plt.bar(
        comparison["model"],
        comparison["test_accuracy"] * 100
    )

    plt.ylabel("Test Accuracy (%)")
    plt.title("Knowledge Distillation Comparison")
    plt.tight_layout()

    plt.savefig(
        output / "test_accuracy_comparison.png",
        dpi=150
    )

    plt.close()

    print("\nFinal Student Comparison:")
    print(comparison.to_string(index=False))

    print("\nKnowledge distillation completed successfully.")


if __name__ == "__main__":
    main()