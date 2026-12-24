import json
import torch
import torch.nn.functional as F
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from torchvision import transforms

from project_utils import (
    BASE_DIR,
    RESULTS_DIR,
    SEED,
    DEVICE,
    CLASSES,
    CONDITIONS,
    load_model,
    get_loader,
    normalize,
    corrupt,
    evaluate
)

EPOCHS = 3
LR = 0.0001

CHECKPOINT_DIR = BASE_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

CHECKPOINT = CHECKPOINT_DIR / "heritage_hardened.pt"

TRAIN_TRANSFORM = transforms.Compose([
    transforms.RandomResizedCrop(
        224, scale=(0.8, 1.0)
    ),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(10),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15,
        saturation=0.15
    ),
    transforms.ToTensor()
])


def validation_accuracy(model, loader, sigma):
    model.eval()
    correct = 0
    total = 0

    generator = torch.Generator().manual_seed(SEED)

    with torch.inference_mode():
        for images, labels in loader:
            images = corrupt(
                images,
                "Gaussian Noise",
                sigma,
                generator
            )

            predictions = model(
                normalize(images.to(DEVICE))
            ).argmax(1).cpu()

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    return correct / total


def train_hardened():
    torch.manual_seed(SEED)

    model = load_model().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=0.0001
    )

    train_loader = get_loader(
        "train",
        batch_size=32,
        transform=TRAIN_TRANSFORM
    )

    val_loader = get_loader("validation")

    history = []
    best_score = -1.0

    generator = torch.Generator().manual_seed(SEED)

    print("Device:", DEVICE)
    print("Training samples:", len(train_loader.dataset))
    print("Noise augmentation: 50% clean, 50% noisy")
    print("Noise levels: 0.05, 0.10, 0.20")

    for epoch in range(EPOCHS):
        model.train()

        correct = 0
        total = 0
        total_loss = 0

        for step, (images, labels) in enumerate(
            train_loader, start=1
        ):
            half = images.size(0) // 2

            noisy = images[half:]

            noise_levels = torch.tensor([
                0.05, 0.10, 0.20
            ])

            selected = torch.randint(
                0, 3,
                (len(noisy),),
                generator=generator
            )

            sigmas = noise_levels[selected].view(
                -1, 1, 1, 1
            )

            noise = torch.randn(
                noisy.shape,
                generator=generator
            ) * sigmas

            noisy = (noisy + noise).clamp(0, 1)

            mixed = torch.cat([
                images[:half], noisy
            ], dim=0)

            labels = labels.to(DEVICE)

            optimizer.zero_grad()

            logits = model(
                normalize(mixed.to(DEVICE))
            )

            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += (
                loss.item() * labels.size(0)
            )

            total += labels.size(0)

            correct += (
                logits.argmax(1) == labels
            ).sum().item()

            if step % 50 == 0:
                print(
                    f"Epoch {epoch+1}/{EPOCHS} | "
                    f"Batch {step}/{len(train_loader)} | "
                    f"Loss {loss.item():.4f}",
                    flush=True
                )

        clean = validation_accuracy(
            model, val_loader, 0
        )

        robust = validation_accuracy(
            model, val_loader, 0.20
        )

        score = 0.6 * clean + 0.4 * robust

        row = {
            "epoch": epoch + 1,
            "training_loss": total_loss / total,
            "training_accuracy": correct / total,
            "validation_clean_accuracy": clean,
            "validation_noisy_accuracy": robust,
            "selection_score": score
        }

        history.append(row)

        print(
            f"\nEpoch {epoch+1} completed | "
            f"Clean={clean*100:.2f}% | "
            f"Noisy={robust*100:.2f}% | "
            f"Score={score:.4f}",
            flush=True
        )

        if score > best_score:
            best_score = score

            torch.save({
                "model_state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "classes": CLASSES,
                "epoch": epoch + 1,
                "validation_clean_accuracy": clean,
                "validation_noisy_accuracy": robust,
                "selection_score": score
            }, CHECKPOINT)

            print("Best checkpoint saved.")

    pd.DataFrame(history).to_csv(
        RESULTS_DIR / "hardening_training_history.csv",
        index=False
    )

    checkpoint = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    return model.eval(), checkpoint["epoch"]


def main():
    print("=" * 65)
    print("MIRAS AI - GAUSSIAN NOISE HARDENING")
    print("Student: Saliha Zeynep Cire - 74149")
    print("=" * 65)

    hardened, selected_epoch = train_hardened()

    print("\nSELECTED EPOCH:", selected_epoch)
    print("\nFINAL HELD-OUT TEST EVALUATION")

    baseline = load_model().to(DEVICE)
    test_loader = get_loader("test")

    base_results, base_slices = evaluate(
        baseline, test_loader, "Baseline"
    )

    hard_results, hard_slices = evaluate(
        hardened, test_loader, "Hardened"
    )

    results = pd.concat(
        [base_results, hard_results],
        ignore_index=True
    )

    slices = pd.concat(
        [base_slices, hard_slices],
        ignore_index=True
    )

    results.to_csv(
        RESULTS_DIR / "test_robustness_comparison.csv",
        index=False
    )

    slices.to_csv(
        RESULTS_DIR / "test_error_slices.csv",
        index=False
    )

    comparison = results.pivot(
        index=["corruption", "severity"],
        columns="model",
        values="accuracy"
    ).reset_index()

    comparison["improvement_pp"] = (
        comparison["Hardened"]
        - comparison["Baseline"]
    ) * 100

    comparison.to_csv(
        RESULTS_DIR / "hardening_comparison.csv",
        index=False
    )

    print("\nHARDENING COMPARISON")
    print(comparison.round(4).to_string(index=False))

    clean = comparison[
        (comparison["corruption"] == "Gaussian Noise")
        & (comparison["severity"] == 0)
    ].iloc[0]

    noisy = comparison[
        (comparison["corruption"] == "Gaussian Noise")
        & (comparison["severity"] == 0.20)
    ].iloc[0]

    summary = {
        "student_id": 74149,
        "project": "Miras AI",
        "mitigation": "Gaussian noise augmentation",
        "training_epochs": EPOCHS,
        "selected_epoch": selected_epoch,
        "learning_rate": LR,
        "test_samples": len(test_loader.dataset),
        "baseline_clean_accuracy": float(clean["Baseline"]),
        "hardened_clean_accuracy": float(clean["Hardened"]),
        "clean_change_pp": float(clean["improvement_pp"]),
        "baseline_noise_020_accuracy": float(noisy["Baseline"]),
        "hardened_noise_020_accuracy": float(noisy["Hardened"]),
        "noise_improvement_pp": float(noisy["improvement_pp"]),
        "checkpoint_size_mb": (
            CHECKPOINT.stat().st_size / 1_000_000
        )
    }

    (RESULTS_DIR / "hardening_summary.json").write_text(
        json.dumps(summary, indent=4)
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5)
    )

    for ax, kind in zip(axes, CONDITIONS):
        for name, color in [
            ("Baseline", "#dc2626"),
            ("Hardened", "#059669")
        ]:
            subset = results[
                (results["corruption"] == kind)
                & (results["model"] == name)
            ]

            ax.plot(
                subset["severity"],
                subset["accuracy"] * 100,
                marker="o",
                color=color,
                linewidth=2,
                label=name
            )

        ax.set_title(kind)
        ax.set_xlabel("Severity / Factor")
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.set_xticks(CONDITIONS[kind])
        ax.grid(alpha=0.25)
        ax.legend()

    fig.suptitle(
        "Miras AI - Before and After Hardening",
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "hardening_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nFINAL SUMMARY")
    print(json.dumps(summary, indent=4))
    print("PROJECT HARDENING EXPERIMENT COMPLETED.")


if __name__ == "__main__":
    main()
