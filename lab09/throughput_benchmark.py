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


BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]

OUTPUT = RESULTS / "throughput"
OUTPUT.mkdir(parents=True, exist_ok=True)


def main():
    set_seed()

    torch.set_num_threads(DEFAULT_THREADS)

    model = load_model()

    sample, label, index = get_sample()

    results = []
    raw_records = []
    round_records = []

    print("Task 3 - Throughput Benchmark")
    print("CPU threads:", DEFAULT_THREADS)
    print("Batch sizes:", BATCH_SIZES)

    for batch_size in BATCH_SIZES:

        batch = sample.repeat(batch_size, 1, 1, 1)

        all_timings = []

        print(f"\nBenchmarking batch size {batch_size}")

        for run in range(1, ROUNDS + 1):

            timings = measure_latency(
                lambda: model(batch),
                warmup=WARMUP,
                repetitions=REPETITIONS
            )

            all_timings.extend(timings.tolist())

            round_metrics = summarize(
                timings,
                batch_size=batch_size
            )

            round_records.append({
                "batch_size": batch_size,
                "round": run,
                **round_metrics
            })

            for iteration, latency in enumerate(timings, 1):

                raw_records.append({
                    "batch_size": batch_size,
                    "round": run,
                    "iteration": iteration,
                    "latency_ms": latency
                })

        metrics = summarize(
            all_timings,
            batch_size=batch_size
        )

        metrics.update({
            "batch_size": batch_size,
            "latency_per_sample_ms": (
                metrics["mean_ms"] / batch_size
            ),
            "cpu_threads": DEFAULT_THREADS
        })

        results.append(metrics)

        print(
            f"Mean batch latency: "
            f"{metrics['mean_ms']:.6f} ms"
        )

        print(
            f"Throughput: "
            f"{metrics['throughput_samples_per_second']:.2f} "
            f"samples/sec"
        )

        print(
            f"Latency per sample: "
            f"{metrics['latency_per_sample_ms']:.6f} ms"
        )

    df = pd.DataFrame(results)

    throughput_column = "throughput_samples_per_second"

    baseline_throughput = df.iloc[0][throughput_column]

    df["throughput_speedup"] = (
        df[throughput_column] / baseline_throughput
    )

    df["batch_efficiency_percent"] = (
        df["throughput_speedup"] /
        df["batch_size"] * 100
    )

    df["throughput_gain_percent"] = (
        df[throughput_column].pct_change() * 100
    )

    df.to_csv(
        OUTPUT / "throughput_comparison.csv",
        index=False
    )

    pd.DataFrame(raw_records).to_csv(
        OUTPUT / "raw_measurements.csv",
        index=False
    )

    pd.DataFrame(round_records).to_csv(
        OUTPUT / "round_summary.csv",
        index=False
    )

    best = df.loc[df[throughput_column].idxmax()]

    summary = {
        "model": "TeacherCNN",
        "device": "CPU",
        "precision": "FP32",
        "cpu_threads": DEFAULT_THREADS,
        "sample_index": index,
        "rounds": ROUNDS,
        "best_batch_size": int(best["batch_size"]),
        "maximum_throughput": float(
            best[throughput_column]
        ),
        "baseline_throughput": float(
            baseline_throughput
        ),
        "maximum_throughput_speedup": float(
            best["throughput_speedup"]
        ),
        "total_measurements": len(raw_records)
    }

    save_json(
        summary,
        OUTPUT / "throughput_summary.json"
    )

    # Throughput comparison

    plt.figure(figsize=(10, 6))

    plt.plot(
        df["batch_size"],
        df[throughput_column],
        marker="o",
        linewidth=2
    )

    plt.xscale("log", base=2)
    plt.xticks(BATCH_SIZES, BATCH_SIZES)
    plt.xlabel("Batch size")
    plt.ylabel("Throughput (samples/sec)")
    plt.title("Throughput vs Batch Size")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "throughput_vs_batch_size.png",
        dpi=200
    )

    plt.close()

    # Batch latency

    plt.figure(figsize=(10, 6))

    for column, label_text in [
        ("mean_ms", "Mean"),
        ("p50_ms", "P50"),
        ("p95_ms", "P95"),
        ("p99_ms", "P99")
    ]:
        plt.plot(
            df["batch_size"],
            df[column],
            marker="o",
            label=label_text
        )

    plt.xscale("log", base=2)
    plt.xticks(BATCH_SIZES, BATCH_SIZES)
    plt.xlabel("Batch size")
    plt.ylabel("Batch latency (ms)")
    plt.title("Batch Size and Inference Latency")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "batch_latency.png",
        dpi=200
    )

    plt.close()

    # Latency per sample

    plt.figure(figsize=(10, 6))

    plt.plot(
        df["batch_size"],
        df["latency_per_sample_ms"],
        marker="o",
        color="green"
    )

    plt.xscale("log", base=2)
    plt.xticks(BATCH_SIZES, BATCH_SIZES)
    plt.xlabel("Batch size")
    plt.ylabel("Average processing time per sample (ms)")
    plt.title("Processing Time per Sample")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "latency_per_sample.png",
        dpi=200
    )

    plt.close()

    # Throughput speedup

    plt.figure(figsize=(10, 6))

    plt.plot(
        df["batch_size"],
        df["throughput_speedup"],
        marker="o",
        label="Measured speedup"
    )

    plt.plot(
        BATCH_SIZES,
        BATCH_SIZES,
        linestyle="--",
        label="Ideal linear speedup"
    )

    plt.xscale("log", base=2)
    plt.xticks(BATCH_SIZES, BATCH_SIZES)
    plt.xlabel("Batch size")
    plt.ylabel("Throughput speedup")
    plt.title("Measured vs Ideal Throughput Scaling")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "throughput_speedup.png",
        dpi=200
    )

    plt.close()

    # Batch efficiency

    plt.figure(figsize=(10, 6))

    plt.bar(
        df["batch_size"].astype(str),
        df["batch_efficiency_percent"]
    )

    plt.xlabel("Batch size")
    plt.ylabel("Scaling efficiency (%)")
    plt.title("Batch Processing Efficiency")
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "batch_efficiency.png",
        dpi=200
    )

    plt.close()

    print("\nFinal Throughput Results:")

    print(
        df[[
            "batch_size",
            "mean_ms",
            "p95_ms",
            throughput_column,
            "latency_per_sample_ms",
            "throughput_speedup",
            "batch_efficiency_percent"
        ]].to_string(index=False)
    )

    print("\nBest batch size:", summary["best_batch_size"])

    print(
        "Maximum throughput:",
        summary["maximum_throughput"]
    )

    print(
        "Total measurements:",
        summary["total_measurements"]
    )

    print("\nThroughput benchmark completed successfully.")


if __name__ == "__main__":
    main()