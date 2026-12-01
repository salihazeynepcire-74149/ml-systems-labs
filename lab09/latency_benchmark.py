import time

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from benchmark_utils import (
    set_seed,
    load_model,
    get_sample,
    measure_latency,
    summarize,
    save_json,
    RESULTS,
    DEFAULT_THREADS,
    WARMUP,
    REPETITIONS,
    ROUNDS
)


OUTPUT = RESULTS / "latency"
OUTPUT.mkdir(parents=True, exist_ok=True)


@torch.inference_mode()
def measure_cold_start(sample):
    records = []

    for run in range(1, ROUNDS + 1):
        start = time.perf_counter_ns()

        model = load_model()

        loaded = time.perf_counter_ns()

        model(sample)

        finished = time.perf_counter_ns()

        records.append({
            "round": run,
            "model_loading_ms": (loaded - start) / 1e6,
            "first_inference_ms": (finished - loaded) / 1e6,
            "total_cold_start_ms": (finished - start) / 1e6
        })

        del model

    return pd.DataFrame(records)


def main():
    set_seed()
    torch.set_num_threads(DEFAULT_THREADS)

    sample, label, index = get_sample()

    print("Task 2 - Latency Benchmark")
    print("CPU threads:", DEFAULT_THREADS)
    print("Sample index:", index)
    print("Warm-up iterations:", WARMUP)
    print("Measured iterations:", REPETITIONS)
    print("Benchmark rounds:", ROUNDS)

    cold_results = measure_cold_start(sample)

    cold_results.to_csv(
        OUTPUT / "cold_start_measurements.csv",
        index=False
    )

    model = load_model()

    raw_records = []
    round_records = []
    all_timings = []

    for run in range(1, ROUNDS + 1):
        timings = measure_latency(
            lambda: model(sample),
            warmup=WARMUP,
            repetitions=REPETITIONS
        )

        all_timings.extend(timings.tolist())

        metrics = summarize(timings)

        round_records.append({
            "round": run,
            **metrics
        })

        for iteration, latency in enumerate(timings, 1):
            raw_records.append({
                "round": run,
                "iteration": iteration,
                "latency_ms": latency
            })

        print(
            f"Round {run}/{ROUNDS} | "
            f"Mean: {metrics['mean_ms']:.6f} ms | "
            f"P50: {metrics['p50_ms']:.6f} ms | "
            f"P95: {metrics['p95_ms']:.6f} ms | "
            f"P99: {metrics['p99_ms']:.6f} ms"
        )

    raw_df = pd.DataFrame(raw_records)
    rounds_df = pd.DataFrame(round_records)

    raw_df.to_csv(
        OUTPUT / "raw_latency_measurements.csv",
        index=False
    )

    rounds_df.to_csv(
        OUTPUT / "round_summary.csv",
        index=False
    )

    final_metrics = summarize(all_timings)

    final_metrics.update({
        "model": "TeacherCNN",
        "precision": "FP32",
        "device": "CPU",
        "batch_size": 1,
        "cpu_threads": DEFAULT_THREADS,
        "sample_index": index,
        "warmup_iterations": WARMUP,
        "rounds": ROUNDS,
        "mean_model_loading_ms": float(
            cold_results["model_loading_ms"].mean()
        ),
        "mean_first_inference_ms": float(
            cold_results["first_inference_ms"].mean()
        ),
        "mean_cold_start_ms": float(
            cold_results["total_cold_start_ms"].mean()
        ),
        "cold_start_scope": (
            "Model loading and first inference "
            "within an existing Python process"
        )
    })

    save_json(
        final_metrics,
        OUTPUT / "latency_summary.json"
    )

    pd.DataFrame([final_metrics]).to_csv(
        OUTPUT / "latency_summary.csv",
        index=False
    )

    # Latency histogram

    plt.figure(figsize=(10, 6))

    plt.hist(
        all_timings,
        bins=40,
        color="steelblue",
        edgecolor="white"
    )

    for key, color, label_text in [
        ("p50_ms", "green", "P50"),
        ("p95_ms", "orange", "P95"),
        ("p99_ms", "red", "P99")
    ]:
        plt.axvline(
            final_metrics[key],
            color=color,
            linestyle="--",
            label=(
                f"{label_text}: "
                f"{final_metrics[key]:.4f} ms"
            )
        )

    plt.xlabel("Inference latency (ms)")
    plt.ylabel("Frequency")
    plt.title("Inference Latency Distribution")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "latency_histogram.png",
        dpi=200
    )

    plt.close()

    # Percentile comparison

    plt.figure(figsize=(8, 5))

    plt.bar(
        ["P50", "P95", "P99"],
        [
            final_metrics["p50_ms"],
            final_metrics["p95_ms"],
            final_metrics["p99_ms"]
        ],
        color=["green", "orange", "red"]
    )

    plt.ylabel("Latency (ms)")
    plt.title("Inference Latency Percentiles")
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "latency_percentiles.png",
        dpi=200
    )

    plt.close()

    # Latency across benchmark rounds

    plt.figure(figsize=(9, 5))

    for column, label_text in [
        ("p50_ms", "P50"),
        ("p95_ms", "P95"),
        ("p99_ms", "P99")
    ]:
        plt.plot(
            rounds_df["round"],
            rounds_df[column],
            marker="o",
            label=label_text
        )

    plt.xlabel("Benchmark round")
    plt.ylabel("Latency (ms)")
    plt.title("Latency Variation Across Rounds")
    plt.xticks(range(1, ROUNDS + 1))
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "round_variation.png",
        dpi=200
    )

    plt.close()

    # Cold-start comparison

    plt.figure(figsize=(9, 5))

    plt.bar(
        [
            "Model loading",
            "First inference",
            "Steady-state inference"
        ],
        [
            final_metrics["mean_model_loading_ms"],
            final_metrics["mean_first_inference_ms"],
            final_metrics["mean_ms"]
        ],
        color=["steelblue", "orange", "green"]
    )

    plt.ylabel("Mean latency (ms)")
    plt.title("Cold-Start vs Steady-State Latency")
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "cold_start_comparison.png",
        dpi=200
    )

    plt.close()

    print("\nFinal Latency Results:")

    for key, value in final_metrics.items():
        print(f"{key}: {value}")

    print("\nLatency benchmark completed successfully.")


if __name__ == "__main__":
    main()