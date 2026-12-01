import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from benchmark_utils import (
    set_seed,
    measure_latency,
    summarize,
    save_json,
    RESULTS,
    DEFAULT_THREADS,
    WARMUP,
    REPETITIONS,
    ROUNDS
)


MATRIX_SIZES = [128, 256, 512, 1024, 2048]

VECTOR_SIZES = [
    100_000,
    1_000_000,
    5_000_000,
    10_000_000,
    20_000_000
]

PUBLISHED_MEMORY_BANDWIDTH = 100.0

OUTPUT = RESULTS / "hardware"
OUTPUT.mkdir(parents=True, exist_ok=True)


def benchmark_operations(
    function,
    operation_type,
    size,
    raw_records
):
    all_timings = []

    for run in range(1, ROUNDS + 1):
        timings = measure_latency(
            function,
            warmup=WARMUP,
            repetitions=REPETITIONS
        )

        all_timings.extend(timings.tolist())

        for iteration, latency in enumerate(timings, 1):
            raw_records.append({
                "operation": operation_type,
                "size": size,
                "round": run,
                "iteration": iteration,
                "latency_ms": latency
            })

    return summarize(all_timings)


def main():
    set_seed()

    torch.set_num_threads(DEFAULT_THREADS)
    torch.set_num_interop_threads(1)

    matrix_results = []
    memory_results = []
    raw_records = []

    print("Task 5 - Hardware Benchmark")
    print("CPU threads:", DEFAULT_THREADS)
    print("Precision: FP32")

    # Matrix multiplication benchmark

    print("\nMatrix Multiplication Benchmark")

    for n in MATRIX_SIZES:

        a = torch.randn(n, n, dtype=torch.float32)
        b = torch.randn(n, n, dtype=torch.float32)
        c = torch.empty_like(a)

        metrics = benchmark_operations(
            lambda: torch.mm(a, b, out=c),
            "matrix_multiplication",
            n,
            raw_records
        )

        flops = 2 * n ** 3
        seconds = metrics["mean_ms"] / 1000

        gflops = flops / seconds / 1e9

        minimum_bytes = 3 * n * n * 4

        arithmetic_intensity = flops / minimum_bytes

        matrix_results.append({
            "matrix_size": n,
            "flops": flops,
            "minimum_bytes": minimum_bytes,
            "arithmetic_intensity": arithmetic_intensity,
            "gflops": gflops,
            **metrics
        })

        print(
            f"Matrix {n} x {n} | "
            f"Mean: {metrics['mean_ms']:.6f} ms | "
            f"GFLOPS: {gflops:.4f}"
        )

        del a, b, c

    # Memory bandwidth benchmark

    print("\nVector Addition Benchmark")

    for n in VECTOR_SIZES:

        a = torch.randn(n, dtype=torch.float32)
        b = torch.randn(n, dtype=torch.float32)
        c = torch.empty_like(a)

        metrics = benchmark_operations(
            lambda: torch.add(a, b, out=c),
            "vector_addition",
            n,
            raw_records
        )

        bytes_transferred = 3 * n * 4
        seconds = metrics["mean_ms"] / 1000

        bandwidth = bytes_transferred / seconds / 1e9

        memory_results.append({
            "vector_size": n,
            "working_set_mb": bytes_transferred / 1e6,
            "bytes_transferred": bytes_transferred,
            "bandwidth_gb_s": bandwidth,
            "arithmetic_intensity": 1 / 12,
            **metrics
        })

        print(
            f"Vector size: {n:,} | "
            f"Mean: {metrics['mean_ms']:.6f} ms | "
            f"Bandwidth: {bandwidth:.4f} GB/s"
        )

        del a, b, c

    matrix_df = pd.DataFrame(matrix_results)
    memory_df = pd.DataFrame(memory_results)

    # Empirical compute reference

    empirical_compute_peak = float(
        matrix_df["gflops"].max()
    )

    # Use large vectors to reduce cache effects

    large_vectors = memory_df[
        memory_df["working_set_mb"] >= 120
    ]

    empirical_memory_peak = float(
        large_vectors["bandwidth_gb_s"].max()
    )

    ridge_point = (
        empirical_compute_peak / empirical_memory_peak
    )

    matrix_df["empirical_compute_efficiency_percent"] = (
        matrix_df["gflops"] /
        empirical_compute_peak * 100
    )

    matrix_df["estimated_bottleneck"] = np.where(
        matrix_df["arithmetic_intensity"] >= ridge_point,
        "Compute-bound candidate",
        "Memory-bound candidate"
    )

    memory_df["published_bandwidth_ratio_percent"] = (
        memory_df["bandwidth_gb_s"] /
        PUBLISHED_MEMORY_BANDWIDTH * 100
    )

    memory_df["estimated_bottleneck"] = np.where(
        memory_df["arithmetic_intensity"] >= ridge_point,
        "Compute-bound candidate",
        "Memory-bound candidate"
    )

    matrix_df.to_csv(
        OUTPUT / "matrix_multiplication.csv",
        index=False
    )

    memory_df.to_csv(
        OUTPUT / "memory_bandwidth.csv",
        index=False
    )

    pd.DataFrame(raw_records).to_csv(
        OUTPUT / "raw_measurements.csv",
        index=False
    )

    best_matrix = matrix_df.loc[
        matrix_df["gflops"].idxmax()
    ]

    best_memory = memory_df.loc[
        memory_df["bandwidth_gb_s"].idxmax()
    ]

    summary = {
        "device": "CPU",
        "precision": "FP32",
        "cpu_threads": DEFAULT_THREADS,
        "empirical_compute_peak_gflops": (
            empirical_compute_peak
        ),
        "best_matrix_size": int(
            best_matrix["matrix_size"]
        ),
        "maximum_observed_bandwidth_gb_s": float(
            best_memory["bandwidth_gb_s"]
        ),
        "large_vector_bandwidth_gb_s": (
            empirical_memory_peak
        ),
        "published_soc_bandwidth_gb_s": (
            PUBLISHED_MEMORY_BANDWIDTH
        ),
        "published_cpu_fp32_peak_gflops": None,
        "empirical_ridge_point_flops_per_byte": (
            ridge_point
        ),
        "total_measurements": len(raw_records),
        "compute_reference": (
            "Maximum measured FP32 matrix "
            "multiplication performance"
        ),
        "memory_reference": (
            "Maximum measured effective bandwidth "
            "for working sets of at least 120 MB"
        ),
        "published_bandwidth_source": (
            "https://www.apple.com/newsroom/2022/06/"
            "apple-unveils-m2-with-breakthrough-"
            "performance-and-capabilities/"
        )
    }

    save_json(
        summary,
        OUTPUT / "hardware_summary.json"
    )

    # Compute performance

    plt.figure(figsize=(10, 6))

    plt.plot(
        matrix_df["matrix_size"],
        matrix_df["gflops"],
        marker="o",
        linewidth=2
    )

    plt.axhline(
        empirical_compute_peak,
        linestyle="--",
        label="Empirical compute reference"
    )

    plt.xscale("log", base=2)
    plt.xticks(MATRIX_SIZES, MATRIX_SIZES)
    plt.xlabel("Matrix dimension")
    plt.ylabel("Performance (GFLOPS)")
    plt.title("FP32 Matrix Multiplication Performance")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "compute_performance.png",
        dpi=200
    )

    plt.close()

    # Matrix multiplication latency

    plt.figure(figsize=(10, 6))

    plt.plot(
        matrix_df["matrix_size"],
        matrix_df["mean_ms"],
        marker="o"
    )

    plt.xscale("log", base=2)
    plt.yscale("log")
    plt.xticks(MATRIX_SIZES, MATRIX_SIZES)
    plt.xlabel("Matrix dimension")
    plt.ylabel("Mean latency (ms)")
    plt.title("Matrix Multiplication Latency")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "matrix_latency.png",
        dpi=200
    )

    plt.close()

    # Memory bandwidth

    plt.figure(figsize=(10, 6))

    plt.plot(
        memory_df["working_set_mb"],
        memory_df["bandwidth_gb_s"],
        marker="o",
        linewidth=2,
        label="Measured effective bandwidth"
    )

    plt.axhline(
        PUBLISHED_MEMORY_BANDWIDTH,
        color="red",
        linestyle="--",
        label="Published M2 SoC bandwidth"
    )

    plt.xscale("log")
    plt.xlabel("Working set size (MB)")
    plt.ylabel("Effective bandwidth (GB/s)")
    plt.title("Vector Addition Memory Bandwidth")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "memory_bandwidth.png",
        dpi=200
    )

    plt.close()

    # Compute efficiency

    plt.figure(figsize=(10, 6))

    plt.bar(
        matrix_df["matrix_size"].astype(str),
        matrix_df[
            "empirical_compute_efficiency_percent"
        ]
    )

    plt.xlabel("Matrix dimension")
    plt.ylabel("Empirical compute efficiency (%)")
    plt.title("Compute Efficiency Relative to Measured Peak")
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "compute_efficiency.png",
        dpi=200
    )

    plt.close()

    # Empirical roofline model

    intensity = np.logspace(-2, 4, 500)

    roofline = np.minimum(
        empirical_compute_peak,
        empirical_memory_peak * intensity
    )

    plt.figure(figsize=(11, 7))

    plt.loglog(
        intensity,
        roofline,
        linewidth=2,
        label="Empirical roofline"
    )

    plt.scatter(
        matrix_df["arithmetic_intensity"],
        matrix_df["gflops"],
        label="Matrix multiplication",
        marker="o"
    )

    vector_gflops = (
        memory_df["bandwidth_gb_s"] / 12
    )

    plt.scatter(
        memory_df["arithmetic_intensity"],
        vector_gflops,
        marker="s",
        label="Vector addition"
    )

    plt.axvline(
        ridge_point,
        linestyle="--",
        color="red",
        label=f"Ridge point: {ridge_point:.2f}"
    )

    plt.xlabel("Arithmetic intensity (FLOPs/byte)")
    plt.ylabel("Performance (GFLOPS)")
    plt.title("Empirical Roofline Analysis")
    plt.legend()
    plt.grid(alpha=0.3, which="both")
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "roofline_analysis.png",
        dpi=200
    )

    plt.close()

    print("\nFinal Matrix Multiplication Results:")

    print(
        matrix_df[[
            "matrix_size",
            "mean_ms",
            "gflops",
            "arithmetic_intensity",
            "empirical_compute_efficiency_percent",
            "estimated_bottleneck"
        ]].to_string(index=False)
    )

    print("\nFinal Memory Bandwidth Results:")

    print(
        memory_df[[
            "vector_size",
            "working_set_mb",
            "mean_ms",
            "bandwidth_gb_s",
            "published_bandwidth_ratio_percent",
            "estimated_bottleneck"
        ]].to_string(index=False)
    )

    print("\nEmpirical compute peak:", empirical_compute_peak)
    print("Large-vector bandwidth:", empirical_memory_peak)
    print("Ridge point:", ridge_point)
    print("Total measurements:", len(raw_records))

    print("\nHardware benchmark completed successfully.")


if __name__ == "__main__":
    main()