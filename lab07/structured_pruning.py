from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import TeacherCNN, count_parameters
from dataset import get_dataloaders
from train_baseline import set_seed, train_epoch, evaluate


PRUNING_LEVELS = [0.10, 0.25, 0.50]
FINETUNE_EPOCHS = 3
SEED = 42


def select_filters(weight, amount):

    scores = weight.detach().flatten(1).norm(
        p=2,
        dim=1
    )

    keep = max(
        1,
        weight.shape[0] - round(weight.shape[0] * amount)
    )

    indices = torch.topk(
        scores,
        k=keep
    ).indices

    return indices.sort().values


def build_pruned_model(baseline, amount):

    conv1 = baseline.features[0]
    conv2 = baseline.features[3]
    conv3 = baseline.features[6]

    keep1 = select_filters(
        conv1.weight,
        amount
    )

    keep2 = select_filters(
        conv2.weight,
        amount
    )

    keep3 = select_filters(
        conv3.weight,
        amount
    )

    channels = (
        len(keep1),
        len(keep2),
        len(keep3)
    )

    model = TeacherCNN(channels=channels)

    with torch.no_grad():

        model.features[0].weight.copy_(
            conv1.weight[keep1]
        )

        model.features[0].bias.copy_(
            conv1.bias[keep1]
        )

        model.features[3].weight.copy_(
            conv2.weight[keep2][:, keep1]
        )

        model.features[3].bias.copy_(
            conv2.bias[keep2]
        )

        model.features[6].weight.copy_(
            conv3.weight[keep3][:, keep2]
        )

        model.features[6].bias.copy_(
            conv3.bias[keep3]
        )

        flattened_indices = torch.cat([
            torch.arange(
                int(channel) * 49,
                (int(channel) + 1) * 49
            )
            for channel in keep3
        ])

        model.classifier[1].weight.copy_(
            baseline.classifier[1].weight[
                :, flattened_indices
            ]
        )

        model.classifier[1].bias.copy_(
            baseline.classifier[1].bias
        )

        model.classifier[3].load_state_dict(
            baseline.classifier[3].state_dict()
        )

    return model, channels


def main():

    set_seed(SEED)
    torch.set_num_threads(4)

    output = Path("results/structured_pruning")
    output.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = Path(
        "checkpoints/structured_pruning"
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    baseline = TeacherCNN()

    baseline.load_state_dict(
        torch.load(
            "checkpoints/teacher_baseline.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    baseline_parameters = count_parameters(baseline)

    criterion = nn.CrossEntropyLoss()

    results = []
    histories = []

    for amount in PRUNING_LEVELS:

        set_seed(SEED)

        train_loader, test_loader = get_dataloaders(
            batch_size=64,
            num_workers=0,
            seed=SEED
        )

        model, channels = build_pruned_model(
            baseline,
            amount
        )

        name = f"structured_{int(amount * 100)}"

        print(f"\nExperiment: {name}")
        print("Remaining channels:", channels)
        print("Parameters:", count_parameters(model))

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

        checkpoint = checkpoint_dir / f"{name}.pt"

        torch.save(
            model.state_dict(),
            checkpoint
        )

        parameters = count_parameters(model)

        results.append({
            "experiment": name,
            "target_pruning_ratio": amount,
            "actual_filter_pruning_ratio": (
                1 - sum(channels) / (32 + 64 + 128)
            ),
            "channels_1": channels[0],
            "channels_2": channels[1],
            "channels_3": channels[2],
            "parameters": parameters,
            "parameter_reduction": (
                1 - parameters / baseline_parameters
            ),
            "accuracy_before_finetuning": before_acc,
            "accuracy_after_finetuning": after_acc,
            "test_loss_before": before_loss,
            "test_loss_after": after_loss,
            "model_size_bytes": checkpoint.stat().st_size
        })

        pd.DataFrame(results).to_csv(
            output / "structured_comparison.csv",
            index=False
        )

        pd.DataFrame(histories).to_csv(
            output / "finetuning_history.csv",
            index=False
        )

        print(
            f"Final accuracy: {after_acc * 100:.2f}%"
        )

    df = pd.DataFrame(results)

    plt.figure(figsize=(8, 5))

    plt.plot(
        df["actual_filter_pruning_ratio"] * 100,
        df["accuracy_before_finetuning"] * 100,
        marker="o",
        label="Before fine-tuning"
    )

    plt.plot(
        df["actual_filter_pruning_ratio"] * 100,
        df["accuracy_after_finetuning"] * 100,
        marker="s",
        label="After fine-tuning"
    )

    plt.xlabel("Removed Filters (%)")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Structured Pruning Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output / "accuracy_comparison.png",
        dpi=150
    )

    plt.close()

    plt.figure(figsize=(8, 5))

    plt.bar(
        df["experiment"],
        df["parameters"]
    )

    plt.axhline(
        baseline_parameters,
        linestyle="--",
        label="Baseline"
    )

    plt.ylabel("Model Parameters")
    plt.title("Structured Pruning Parameter Reduction")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        output / "parameter_comparison.png",
        dpi=150
    )

    plt.close()

    print("\nStructured Pruning Results:")
    print(df.to_string(index=False))

    print("\nStructured pruning completed successfully.")


if __name__ == "__main__":
    main()