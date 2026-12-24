import json
import torch
import torch.nn.functional as F
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from fashion_utils import (
    BASE_DIR,
    RESULTS_DIR,
    SEED,
    load_model,
    normalize,
    get_loader
)

EPSILONS = [0, 0.01, 0.02, 0.03, 0.05, 0.1]
TRAIN_EPSILON = 0.03
EPOCHS = 3
LEARNING_RATE = 0.0001


def fgsm(model, images, labels, epsilon):
    if epsilon == 0:
        return images.detach()

    x = images.detach().clone()
    x.requires_grad_(True)

    logits = model(normalize(x))
    loss = F.cross_entropy(logits, labels)

    gradient = torch.autograd.grad(loss, x)[0]

    adversarial = x + epsilon * gradient.sign()

    return adversarial.clamp(0, 1).detach()


def evaluate(model, loader, epsilon):
    model.eval()

    correct = 0
    total = 0

    for images, labels in loader:
        attacked = fgsm(
            model, images, labels, epsilon
        )

        with torch.no_grad():
            predictions = model(
                normalize(attacked)
            ).argmax(dim=1)

        correct += (
            predictions == labels
        ).sum().item()

        total += labels.size(0)

    return correct, total, correct / total


def adversarial_train(model, loader):
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    history = []

    for epoch in range(EPOCHS):
        model.train()

        total_loss = 0
        correct = 0
        total = 0

        for images, labels in loader:
            half = images.size(0) // 2

            clean_images = images[:half]

            adversarial_images = fgsm(
                model,
                images[half:],
                labels[half:],
                TRAIN_EPSILON
            )

            mixed_images = torch.cat([
                clean_images,
                adversarial_images
            ], dim=0)

            optimizer.zero_grad()

            logits = model(
                normalize(mixed_images)
            )

            loss = F.cross_entropy(
                logits, labels
            )

            loss.backward()
            optimizer.step()

            total_loss += (
                loss.item() * labels.size(0)
            )

            correct += (
                logits.argmax(1) == labels
            ).sum().item()

            total += labels.size(0)

        row = {
            "epoch": epoch + 1,
            "loss": total_loss / total,
            "training_accuracy": correct / total,
            "samples": total
        }

        history.append(row)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Loss: {row['loss']:.4f} | "
            f"Training accuracy: "
            f"{row['training_accuracy'] * 100:.2f}%",
            flush=True
        )

    pd.DataFrame(history).to_csv(
        RESULTS_DIR / "adversarial_training_history.csv",
        index=False
    )

    return model.eval()


def main():
    torch.manual_seed(SEED)

    print("=" * 65)
    print("LAB 11 - TASK 2: FGSM ATTACK AND DEFENCE")
    print("Student: Saliha Zeynep Cire - 74149")
    print("=" * 65)

    baseline = load_model()
    test_loader = get_loader()

    rows = []

    print("\nBASELINE FGSM EVALUATION")

    for epsilon in EPSILONS:
        correct, total, accuracy = evaluate(
            baseline, test_loader, epsilon
        )

        rows.append({
            "model": "Baseline",
            "epsilon": epsilon,
            "correct": correct,
            "test_samples": total,
            "accuracy_percent": accuracy * 100
        })

        print(
            f"epsilon={epsilon:.2f} | "
            f"Accuracy: {accuracy * 100:.2f}%",
            flush=True
        )

    print("\nADVERSARIAL TRAINING")
    print("50% clean + 50% adversarial")
    print("Training epsilon:", TRAIN_EPSILON)
    print("Epochs:", EPOCHS)

    defended = load_model()

    defended = adversarial_train(
        defended,
        get_loader(train=True)
    )

    checkpoint_path = (
        BASE_DIR / "checkpoints"
        / "adversarial_teacher.pt"
    )

    checkpoint_path.parent.mkdir(exist_ok=True)

    torch.save(
        defended.state_dict(),
        checkpoint_path
    )

    print("\nDEFENDED MODEL FGSM EVALUATION")

    for epsilon in EPSILONS:
        correct, total, accuracy = evaluate(
            defended, test_loader, epsilon
        )

        rows.append({
            "model": "Adversarially Trained",
            "epsilon": epsilon,
            "correct": correct,
            "test_samples": total,
            "accuracy_percent": accuracy * 100
        })

        print(
            f"epsilon={epsilon:.2f} | "
            f"Accuracy: {accuracy * 100:.2f}%",
            flush=True
        )

    df = pd.DataFrame(rows)

    df.to_csv(
        RESULTS_DIR / "fgsm_results.csv",
        index=False
    )

    comparison = df.pivot(
        index="epsilon",
        columns="model",
        values="accuracy_percent"
    )

    comparison["improvement_pp"] = (
        comparison["Adversarially Trained"]
        - comparison["Baseline"]
    )

    comparison.to_csv(
        RESULTS_DIR / "fgsm_comparison.csv"
    )

    print("\nCLEAN VS ROBUST ACCURACY")
    print(comparison.round(2).to_string())

    summary = {
        "student_id": 74149,
        "seed": SEED,
        "training_epsilon": TRAIN_EPSILON,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "clean_fraction": 0.5,
        "adversarial_fraction": 0.5,
        "baseline_clean_accuracy_percent": float(
            comparison.loc[0, "Baseline"]
        ),
        "defended_clean_accuracy_percent": float(
            comparison.loc[0, "Adversarially Trained"]
        ),
        "clean_accuracy_change_pp": float(
            comparison.loc[0, "improvement_pp"]
        ),
        "robust_improvement_at_003_pp": float(
            comparison.loc[0.03, "improvement_pp"]
        ),
        "robust_improvement_at_005_pp": float(
            comparison.loc[0.05, "improvement_pp"]
        )
    }

    (RESULTS_DIR / "adversarial_tradeoff.json").write_text(
        json.dumps(summary, indent=4)
    )

    fig, ax = plt.subplots(figsize=(9, 6))

    for name, color in [
        ("Baseline", "#dc2626"),
        ("Adversarially Trained", "#059669")
    ]:
        subset = df[df["model"] == name]

        ax.plot(
            subset["epsilon"],
            subset["accuracy_percent"],
            marker="o",
            linewidth=2,
            color=color,
            label=name
        )

    ax.set_title(
        "FGSM Robustness Before and After "
        "Adversarial Training"
    )

    ax.set_xlabel("Attack strength (epsilon)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_xticks(EPSILONS)
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "fgsm_robustness.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nResults and checkpoint saved.")
    print("TASK 2 COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
