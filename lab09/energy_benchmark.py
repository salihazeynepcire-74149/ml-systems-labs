import time

import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from codecarbon import OfflineEmissionsTracker

from dataset import get_dataloaders

from benchmark_utils import (
    set_seed,
    load_model,
    get_sample,
    save_json,
    RESULTS,
    SEED,
    DEFAULT_THREADS
)


OUTPUT = RESULTS / "energy"
OUTPUT.mkdir(parents=True, exist_ok=True)

TRAINING_EPOCHS = 1
INFERENCE_REPETITIONS = 50000


def create_tracker(name):

    return OfflineEmissionsTracker(
        country_iso_code="POL",
        project_name=name,
        output_dir=str(OUTPUT),
        output_file=f"{name}_emissions.csv",
        measure_power_secs=1,
        tracking_mode="machine",
        log_level="warning",
        save_to_file=True
    )


def extract_results(name, duration, samples, emissions):

    df = pd.read_csv(
        OUTPUT / f"{name}_emissions.csv"
    )

    row = df.iloc[-1]

    energy_kwh = float(
        row["energy_consumed"]
    )

    energy_joules = energy_kwh * 3600000

    return {
        "experiment": name,
        "duration_seconds": duration,
        "samples": samples,
        "energy_kwh": energy_kwh,
        "energy_wh": energy_kwh * 1000,
        "energy_joules": energy_joules,
        "energy_per_sample_mj": (
            energy_joules * 1000 / samples
        ),
        "average_power_watts": (
            energy_joules / duration
        ),
        "emissions_kg_co2eq": float(emissions),
        "emissions_g_co2eq": float(emissions) * 1000,
        "cpu_energy_kwh": float(
            row.get("cpu_energy", 0)
        ),
        "gpu_energy_kwh": float(
            row.get("gpu_energy", 0)
        ),
        "ram_energy_kwh": float(
            row.get("ram_energy", 0)
        ),
        "tracking_mode": "machine",
        "country": "POL",
        "cpu_threads": DEFAULT_THREADS
    }


def training_benchmark():

    set_seed()

    model = load_model()

    model.train()

    train_loader, _ = get_dataloaders(
        batch_size=64,
        num_workers=0,
        seed=SEED
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0001
    )

    criterion = nn.CrossEntropyLoss()

    tracker = create_tracker("training")

    total_samples = 0
    total_correct = 0
    total_loss = 0.0

    print("\nStarting training energy measurement...")

    tracker.start()

    start = time.perf_counter()

    try:

        for epoch in range(TRAINING_EPOCHS):

            for images, labels in train_loader:

                optimizer.zero_grad()

                outputs = model(images)

                loss = criterion(outputs, labels)

                loss.backward()

                optimizer.step()

                total_samples += labels.size(0)

                total_correct += (
                    outputs.argmax(dim=1) == labels
                ).sum().item()

                total_loss += (
                    loss.item() * labels.size(0)
                )

            print(
                f"Epoch {epoch + 1} completed"
            )

    finally:

        duration = time.perf_counter() - start

        emissions = tracker.stop()

    result = extract_results(
        "training",
        duration,
        total_samples,
        emissions
    )

    result.update({
        "epochs": TRAINING_EPOCHS,
        "batch_size": 64,
        "training_accuracy": (
            total_correct / total_samples
        ),
        "training_loss": (
            total_loss / total_samples
        ),
        "workload": (
            "One fine-tuning epoch of "
            "the pretrained teacher CNN"
        )
    })

    return result


@torch.inference_mode()
def inference_benchmark():

    set_seed()

    model = load_model()

    sample, label, index = get_sample()

    model.eval()

    # Warm-up outside the tracked workload

    for _ in range(10):
        model(sample)

    tracker = create_tracker("inference")

    print("\nStarting inference energy measurement...")

    tracker.start()

    start = time.perf_counter()

    try:

        for iteration in range(
            INFERENCE_REPETITIONS
        ):

            model(sample)

            if (iteration + 1) % 10000 == 0:

                print(
                    f"Inference progress: "
                    f"{iteration + 1}/"
                    f"{INFERENCE_REPETITIONS}"
                )

    finally:

        duration = time.perf_counter() - start

        emissions = tracker.stop()

    result = extract_results(
        "inference",
        duration,
        INFERENCE_REPETITIONS,
        emissions
    )

    result.update({
        "batch_size": 1,
        "sample_index": index,
        "workload": (
            "Repeated inference using "
            "the pretrained teacher CNN"
        )
    })

    return result


def main():

    set_seed()

    torch.set_num_threads(DEFAULT_THREADS)
    torch.set_num_interop_threads(1)

    print("Task 6 - Energy Benchmark")
    print("Device: CPU")
    print("CPU threads:", DEFAULT_THREADS)
    print("Country: Poland")
    print("Tracking mode: machine")

    training_result = training_benchmark()

    inference_result = inference_benchmark()

    results = [
        training_result,
        inference_result
    ]

    df = pd.DataFrame(results)

    df.to_csv(
        OUTPUT / "energy_comparison.csv",
        index=False
    )

    save_json(
        {
            "training": training_result,
            "inference": inference_result,
            "limitations": [
                "Energy consumption is estimated.",
                "Machine-level tracking includes "
                "background system activity.",
                "Training includes data loading.",
                "Inference excludes model loading "
                "and input preprocessing.",
                "Training and inference use "
                "different batch sizes.",
                "No external power meter was used."
            ]
        },
        OUTPUT / "energy_summary.json"
    )

    # Energy consumption

    plt.figure(figsize=(8, 5))

    plt.bar(
        df["experiment"],
        df["energy_wh"],
        color=["steelblue", "seagreen"]
    )

    plt.ylabel("Estimated energy (Wh)")
    plt.title("Training vs Inference Energy")
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "energy_comparison.png",
        dpi=200
    )

    plt.close()

    # Energy per sample

    plt.figure(figsize=(8, 5))

    plt.bar(
        df["experiment"],
        df["energy_per_sample_mj"],
        color=["steelblue", "seagreen"]
    )

    plt.ylabel("Estimated energy per sample (mJ)")
    plt.title("Energy Efficiency per Sample")
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "energy_per_sample.png",
        dpi=200
    )

    plt.close()

    # Average power

    plt.figure(figsize=(8, 5))

    plt.bar(
        df["experiment"],
        df["average_power_watts"],
        color=["steelblue", "seagreen"]
    )

    plt.ylabel("Estimated average power (W)")
    plt.title("Average Power Consumption")
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "power_comparison.png",
        dpi=200
    )

    plt.close()

    # Carbon emissions

    plt.figure(figsize=(8, 5))

    plt.bar(
        df["experiment"],
        df["emissions_g_co2eq"],
        color=["steelblue", "seagreen"]
    )

    plt.ylabel("Estimated emissions (g CO2eq)")
    plt.title("Carbon Emissions Comparison")
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "emissions_comparison.png",
        dpi=200
    )

    plt.close()

    print("\nFinal Energy Benchmark Results:")

    print(
        df[[
            "experiment",
            "duration_seconds",
            "samples",
            "energy_kwh",
            "energy_joules",
            "energy_per_sample_mj",
            "average_power_watts",
            "emissions_g_co2eq"
        ]].to_string(index=False)
    )

    print("\nTraining details:")

    print("Accuracy:", training_result["training_accuracy"])
    print("Loss:", training_result["training_loss"])

    print("\nEnergy benchmark completed successfully.")


if __name__ == "__main__":
    main()