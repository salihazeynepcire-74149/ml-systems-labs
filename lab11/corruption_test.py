import torch
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from PIL import ImageFilter
from torchvision.transforms.functional import (
    to_pil_image,
    to_tensor
)

from fashion_utils import (
    load_model,
    normalize,
    get_loader,
    RESULTS_DIR,
    SEED
)


def corrupt(images, kind, value, generator):
    if kind == "Gaussian Noise":
        if value == 0:
            return images

        noise = torch.randn(
            images.shape,
            generator=generator
        ) * value

        return (images + noise).clamp(0, 1)

    if kind == "Gaussian Blur":
        if value == 0:
            return images

        return torch.stack([
            to_tensor(
                to_pil_image(image).filter(
                    ImageFilter.GaussianBlur(radius=value)
                )
            )
            for image in images
        ])

    if kind == "Brightness":
        return (images * value).clamp(0, 1)

    raise ValueError(f"Unknown corruption: {kind}")


def evaluate(model, loader, kind, value):
    correct = 0
    total = 0

    generator = torch.Generator().manual_seed(SEED)

    with torch.inference_mode():
        for images, labels in loader:
            images = corrupt(
                images, kind, value, generator
            )

            predictions = model(
                normalize(images)
            ).argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    return correct, total, correct / total


def main():
    model = load_model()
    loader = get_loader()

    experiments = {
        "Gaussian Noise": [0, 0.05, 0.1, 0.2],
        "Gaussian Blur": [0, 1, 2],
        "Brightness": [0.5, 0.75, 1.0, 1.25, 1.5]
    }

    rows = []

    print("=" * 65)
    print("LAB 11 - TASK 1: CORRUPTION ROBUSTNESS")
    print("Student: Saliha Zeynep Cire - 74149")
    print("Model: TeacherCNN FP32")
    print("Dataset: Fashion-MNIST")
    print("Seed:", SEED)
    print("=" * 65)

    for kind, values in experiments.items():
        for value in values:
            correct, total, accuracy = evaluate(
                model, loader, kind, value
            )

            rows.append({
                "corruption": kind,
                "severity": value,
                "correct_predictions": correct,
                "test_samples": total,
                "accuracy": accuracy,
                "accuracy_percent": accuracy * 100
            })

            print(
                f"{kind:16s} | "
                f"Severity: {value:5.2f} | "
                f"Accuracy: {accuracy * 100:6.2f}% | "
                f"{correct}/{total}",
                flush=True
            )

    df = pd.DataFrame(rows)

    baseline = df.loc[
        (df["corruption"] == "Gaussian Noise")
        & (df["severity"] == 0),
        "accuracy_percent"
    ].iloc[0]

    df["accuracy_drop_pp"] = (
        baseline - df["accuracy_percent"]
    )

    df.to_csv(
        RESULTS_DIR / "corruption_results.csv",
        index=False
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(16, 5)
    )

    colors = ["#2563eb", "#dc2626", "#059669"]

    labels = [
        "Noise standard deviation",
        "Blur radius",
        "Brightness factor"
    ]

    for ax, (kind, values), color, label in zip(
        axes, experiments.items(), colors, labels
    ):
        subset = df[df["corruption"] == kind]

        ax.plot(
            subset["severity"],
            subset["accuracy_percent"],
            marker="o",
            linewidth=2,
            color=color
        )

        ax.axhline(
            baseline,
            linestyle="--",
            color="gray",
            label="Clean baseline"
        )

        for x, y in zip(
            subset["severity"],
            subset["accuracy_percent"]
        ):
            ax.annotate(
                f"{y:.1f}%",
                (x, y),
                xytext=(0, 8),
                textcoords="offset points",
                ha="center",
                fontsize=9
            )

        ax.set_title(kind)
        ax.set_xlabel(label)
        ax.set_ylabel("Accuracy (%)")
        ax.set_ylim(0, 105)
        ax.set_xticks(values)
        ax.grid(alpha=0.25)
        ax.legend()

    fig.suptitle(
        "Fashion-MNIST Corruption Robustness | 74149",
        fontsize=15,
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "corruption_curves.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nClean accuracy:", f"{baseline:.2f}%")
    print("CSV and robustness curves saved.")
    print("TASK 1 COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
