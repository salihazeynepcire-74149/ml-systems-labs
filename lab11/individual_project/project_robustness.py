import json
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from project_utils import (
    load_model,
    get_loader,
    evaluate,
    RESULTS_DIR,
    DEVICE,
    CONDITIONS
)


def main():
    print("=" * 65)
    print("MIRAS AI - LAB 11 HARDENING")
    print("Student: Saliha Zeynep Cire - 74149")
    print("Device:", DEVICE)
    print("Evaluation split: Validation")
    print("=" * 65)

    model = load_model().to(DEVICE)
    loader = get_loader("validation")

    results, slices = evaluate(
        model, loader, "Baseline"
    )

    clean_accuracy = results.loc[
        (results["corruption"] == "Gaussian Noise")
        & (results["severity"] == 0),
        "accuracy"
    ].iloc[0]

    results["accuracy_drop_pp"] = (
        clean_accuracy - results["accuracy"]
    ) * 100

    results.to_csv(
        RESULTS_DIR / "validation_robustness.csv",
        index=False
    )

    slices.to_csv(
        RESULTS_DIR / "validation_error_slices.csv",
        index=False
    )

    worst = results.loc[
        results["accuracy"].idxmin()
    ]

    clean_slices = slices[
        (slices["corruption"] == "Gaussian Noise")
        & (slices["severity"] == 0)
    ].sort_values("accuracy")

    worst_slices = slices[
        (slices["corruption"] == worst["corruption"])
        & (slices["severity"] == worst["severity"])
    ].sort_values("accuracy")

    print("\nCLEAN ACCURACY")
    print(f"{clean_accuracy * 100:.2f}%")

    print("\nMOST SERIOUS CORRUPTION")
    print(worst.to_string())

    print("\nWORST FIVE CLASSES - CLEAN")
    print(
        clean_slices.head(5).to_string(index=False)
    )

    print("\nWORST FIVE CLASSES - CORRUPTED")
    print(
        worst_slices.head(5).to_string(index=False)
    )

    diagnosis = {
        "student_id": 74149,
        "project": "Miras AI",
        "selection_split": "validation",
        "clean_accuracy": float(clean_accuracy),
        "worst_corruption": str(worst["corruption"]),
        "worst_severity": float(worst["severity"]),
        "worst_accuracy": float(worst["accuracy"]),
        "accuracy_drop_pp": float(worst["accuracy_drop_pp"])
    }

    (RESULTS_DIR / "diagnosis.json").write_text(
        json.dumps(diagnosis, indent=4)
    )

    fig, axes = plt.subplots(
        1, 3, figsize=(15, 5)
    )

    for ax, kind in zip(axes, CONDITIONS):
        part = results[
            results["corruption"] == kind
        ]

        ax.plot(
            part["severity"],
            part["accuracy"] * 100,
            marker="o",
            linewidth=2,
            color="#2563eb"
        )

        ax.axhline(
            clean_accuracy * 100,
            color="gray",
            linestyle="--"
        )

        ax.set_title(kind)
        ax.set_ylabel("Accuracy (%)")
        ax.set_xlabel("Severity / Factor")
        ax.set_ylim(0, 105)
        ax.set_xticks(CONDITIONS[kind])
        ax.grid(alpha=0.25)

    fig.suptitle(
        "Miras AI - Corruption Robustness | 74149",
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "validation_robustness.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nPROJECT ROBUSTNESS DIAGNOSIS COMPLETED.")


if __name__ == "__main__":
    main()
