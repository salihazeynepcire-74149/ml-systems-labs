import pandas as pd
import torch
import psutil
import matplotlib.pyplot as plt

from benchmark_utils import (
    set_seed,
    load_model,
    get_sample,
    measure_latency,
    summarize,
    save_json,
    RESULTS,
    WARMUP,
    REPETITIONS,
    ROUNDS
)


MAX_THREADS = psutil.cpu_count(logical=True) or 8

THREAD_COUNTS = sorted(
    set([1, 2, 4, 8, MAX_THREADS])
)

OUTPUT = RESULTS / "thread_scaling"
OUTPUT.mkdir(parents=True, exist_ok=True)


def main():
    set_seed()

    torch.set_num_interop_threads(1)

    model = load_model()
    sample, label, index = get_sample()

    results = []
    raw_records = []
    round_records = []

    print("Task 4 - CPU Thread Scaling")
    print("Available CPU cores:", MAX_THREADS)
    print("Thread configurations:", THREAD_COUNTS)

    for threads in THREAD_COUNTS:

        torch.set_num_threads(threads)

        all_timings = []

        print(f"\nBenchmarking {threads} CPU threads")

        for run in range(1, ROUNDS + 1):

            timings = measure_latency(
                lambda: model(sample),
                warmup=WARMUP,
                repetitions=REPETITIONS
            )

            all_timings.extend(timings.tolist())

            round_records.append({
                "cpu_threads": threads,
                "round": run,
                **summarize(timings)
            })

            for iteration, latency in enumerate(timings, 1):

                raw_records.append({
                    "cpu_threads": threads,
                    "round": run,
                    "iteration": iteration,
                    "latency_ms": latency
                })

        metrics = summarize(all_timings)

        metrics["cpu_threads"] = threads

        results.append(metrics)

        print(
            f"Mean latency: "
            f"{metrics['mean_ms']:.6f} ms"
        )

        print(
            f"P95 latency: "
            f"{metrics['p95_ms']:.6f} ms"
        )

        print(
            f"Throughput: "
            f"{metrics['throughput_samples_per_second']:.2f}"
            f" samples/sec"
        )

    df = pd.DataFrame(results)

    baseline_latency = df.loc[
        df["cpu_threads"] == 1,
        "mean_ms"
    ].iloc[0]

    df["speedup"] = (
        baseline_latency / df["mean_ms"]
    )

    df["ideal_speedup"] = df["cpu_threads"]

    df["parallel_efficiency_percent"] = (
        df["speedup"] / df["cpu_threads"] * 100
    )

    df.to_csv(
        OUTPUT / "thread_scaling_comparison.csv",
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

    best = df.loc[df["mean_ms"].idxmin()]

    summary = {
        "model": "TeacherCNN",
        "device": "CPU",
        "precision": "FP32",
        "batch_size": 1,
        "sample_index": index,
        "maximum_available_threads": MAX_THREADS,
        "tested_threads": THREAD_COUNTS,
        "best_thread_count": int(best["cpu_threads"]),
        "minimum_mean_latency_ms": float(
            best["mean_ms"]
        ),
        "maximum_speedup": float(best["speedup"]),
        "maximum_throughput": float(
            best["throughput_samples_per_second"]
        ),
        "interop_threads": 1,
        "total_measurements": len(raw_records)
    }

    save_json(
        summary,
        OUTPUT / "thread_scaling_summary.json"
    )

    # Latency comparison

    plt.figure(figsize=(10, 6))

    for column, name in [
        ("mean_ms", "Mean"),
        ("p50_ms", "P50"),
        ("p95_ms", "P95"),
        ("p99_ms", "P99")
    ]:
        plt.plot(
            df["cpu_threads"],
            df[column],
            marker="o",
            label=name
        )

    plt.xlabel("CPU threads")
    plt.ylabel("Latency (ms)")
    plt.title("Inference Latency vs CPU Threads")
    plt.xticks(THREAD_COUNTS)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "latency_vs_threads.png",
        dpi=200
    )

    plt.close()

    # Throughput comparison

    plt.figure(figsize=(9, 5))

    plt.plot(
        df["cpu_threads"],
        df["throughput_samples_per_second"],
        marker="o"
    )

    plt.xlabel("CPU threads")
    plt.ylabel("Throughput (samples/sec)")
    plt.title("Throughput vs CPU Threads")
    plt.xticks(THREAD_COUNTS)
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "throughput_vs_threads.png",
        dpi=200
    )

    plt.close()

    # Measured versus ideal speedup

    plt.figure(figsize=(10, 6))

    plt.plot(
        df["cpu_threads"],
        df["speedup"],
        marker="o",
        linewidth=2,
        label="Measured speedup"
    )

    plt.plot(
        df["cpu_threads"],
        df["ideal_speedup"],
        linestyle="--",
        label="Ideal linear speedup"
    )

    plt.xlabel("CPU threads")
    plt.ylabel("Speedup")
    plt.title("Measured vs Ideal CPU Scaling")
    plt.xticks(THREAD_COUNTS)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "cpu_speedup.png",
        dpi=200
    )

    plt.close()

    # Parallel efficiency

    plt.figure(figsize=(9, 5))

    plt.bar(
        df["cpu_threads"].astype(str),
        df["parallel_efficiency_percent"]
    )

    plt.axhline(
        100,
        linestyle="--",
        color="red",
        label="Ideal efficiency"
    )

    plt.xlabel("CPU threads")
    plt.ylabel("Parallel efficiency (%)")
    plt.title("CPU Parallel Scaling Efficiency")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "parallel_efficiency.png",
        dpi=200
    )

    plt.close()

    print("\nFinal CPU Thread Scaling Results:")

    print(
        df[[
            "cpu_threads",
            "mean_ms",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "throughput_samples_per_second",
            "speedup",
            "parallel_efficiency_percent"
        ]].to_string(index=False)
    )

    print(
        "\nBest thread count:",
        summary["best_thread_count"]
    )

    print(
        "Maximum speedup:",
        summary["maximum_speedup"]
    )

    print(
        "Total measurements:",
        summary["total_measurements"]
    )

    print("\nCPU thread scaling completed successfully.")


if __name__ == "__main__":
    main()