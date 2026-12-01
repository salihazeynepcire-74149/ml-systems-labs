import copy
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import TeacherCNN
from dataset import get_dataloaders
from train_baseline import set_seed, train_epoch, evaluate


SPARSITY_LEVELS = [0.0, 0.25, 0.50, 0.75, 0.90, 0.95]
METHODS = ["global", "layerwise"]
FINETUNE_EPOCHS = 3
SEED = 42


def get_prunable_layers(model):
    return [
        (module, "weight")
        for module in model.modules()
        if isinstance(module, (nn.Conv2d, nn.Linear))
    ]


def apply_pruning(model, method, amount):
    parameters = get_prunable_layers(model)

    if method == "global":
        prune.global_unstructured(
            parameters,
            pruning_method=prune.L1Unstructured,
            amount=amount
        )

    elif method == "layerwise":
        for module, name in parameters:
            prune.l1_unstructured(
                module,
                name=name,
                amount=amount
            )

    return model


def calculate_sparsity(model):
    total = 0
    zeros = 0

    for module, name in get_prunable_layers(model):
        weight = getattr(module, name).detach()

        total += weight.numel()
        zeros += (weight == 0).sum().item()

    return zeros / total


def remove_pruning_masks(model):
    for module, name in get_prunable_layers(model):
        if hasattr(module, name + "_mask"):
            prune.remove(module, name)

    return model


def main():
    set_seed(SEED)
    torch.set_num_threads(4)

    output = Path("results/unstructured_pruning")
    output.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = Path(
        "checkpoints/unstructured_pruning"
    )
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    baseline = TeacherCNN()

    baseline.load_state_dict(
        torch.load(
            "checkpoints/teacher_baseline.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    criterion = nn.CrossEntropyLoss()

    results = []
    histories = []

    for method in METHODS:
        for amount in SPARSITY_LEVELS:

            set_seed(SEED)

            train_loader, test_loader = get_dataloaders(
                batch_size=64,
                num_workers=0,
                seed=SEED
            )

            name = f"{method}_{int(amount * 100)}"

            print(
                f"\nExperiment: {name}",
                flush=True
            )

            model = copy.deepcopy(baseline)

            model = apply_pruning(
                model,
                method,
                amount
            )

            before_loss, before_acc = evaluate(
                model,
                test_loader,
                criterion
            )

            print(
                f"Accuracy before fine-tuning: "
                f"{before_acc * 100:.2f}%"
            )

            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=0.0001
            )

            for epoch in range(1, FINETUNE_EPOCHS + 1):

                loss, accuracy = train_epoch(
                    model,
                    train_loader,
                    optimizer,
                    criterion
                )

                histories.append({
                    "experiment": name,
                    "epoch": epoch,
                    "train_loss": loss,
                    "train_accuracy": accuracy
                })

                print(
                    f"Fine-tuning {epoch}/"
                    f"{FINETUNE_EPOCHS} | "
                    f"Loss: {loss:.4f} | "
                    f"Accuracy: {accuracy:.4f}",
                    flush=True
                )

            after_loss, after_acc = evaluate(
                model,
                test_loader,
                criterion
            )

            model = remove_pruning_masks(model)

            actual_sparsity = calculate_sparsity(model)

            checkpoint = checkpoint_dir / f"{name}.pt"

            torch.save(
                model.state_dict(),
                checkpoint
            )

            results.append({
                "experiment": name,
                "method": method,
                "target_sparsity": amount,
                "actual_sparsity": actual_sparsity,
                "accuracy_before_finetuning": before_acc,
                "accuracy_after_finetuning": after_acc,
                "test_loss_before": before_loss,
                "test_loss_after": after_loss,
                "model_size_bytes": checkpoint.stat().st_size,
                "finetune_epochs": FINETUNE_EPOCHS
            })

            pd.DataFrame(results).to_csv(
                output / "pruning_comparison.csv",
                index=False
            )

            pd.DataFrame(histories).to_csv(
                output / "finetuning_history.csv",
                index=False
            )

            print(
                f"Final accuracy: {after_acc * 100:.2f}%"
            )

            print(
                f"Actual sparsity: "
                f"{actual_sparsity * 100:.2f}%"
            )

    df = pd.DataFrame(results)

    plt.figure(figsize=(9, 5))

    for method in METHODS:
        subset = df[df["method"] == method]

        plt.plot(
            subset["actual_sparsity"] * 100,
            subset["accuracy_before_finetuning"] * 100,
            marker="o",
            linestyle="--",
            label=f"{method} before fine-tuning"
        )

        plt.plot(
            subset["actual_sparsity"] * 100,
            subset["accuracy_after_finetuning"] * 100,
            marker="s",
            label=f"{method} after fine-tuning"
        )

    plt.xlabel("Weight Sparsity (%)")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Global vs Layer-wise Pruning")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output / "pruning_comparison.png",
        dpi=150
    )

    plt.close()

    print("\nFinal Pruning Comparison:")
    print(df.to_string(index=False))

    print("\nUnstructured pruning completed successfully.")


if __name__ == "__main__":
    main()