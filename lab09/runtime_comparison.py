import numpy as np
import pandas as pd
import torch
import onnxruntime as ort
import matplotlib.pyplot as plt

from benchmark_utils import (
    set_seed,
    load_model,
    get_sample,
    measure_latency,
    summarize,
    save_json,
    RESULTS,
    CHECKPOINTS,
    WARMUP,
    REPETITIONS,
    ROUNDS
)


CPU_THREADS = 1
TOLERANCE = 1e-4

OUTPUT = RESULTS / "runtime_comparison"
OUTPUT.mkdir(parents=True, exist_ok=True)


def main():

    set_seed()

    torch.set_num_threads(CPU_THREADS)
    torch.set_num_interop_threads(1)

    model = load_model()

    sample, label, index = get_sample()

    sample_np = sample.numpy()

    options = ort.SessionOptions()

    options.intra_op_num_threads = CPU_THREADS
    options.inter_op_num_threads = 1

    options.execution_mode = (
        ort.ExecutionMode.ORT_SEQUENTIAL
    )

    options.graph_optimization_level = (
        ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    )

    session = ort.InferenceSession(
        str(CHECKPOINTS / "teacher_baseline.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"]
    )

    input_name = session.get_inputs()[0].name

    def pytorch_inference():
        return model(sample)

    def onnx_inference():
        return session.run(
            None,
            {input_name: sample_np}
        )[0]

    print("Task 7 - Runtime Comparison")
    print("CPU threads:", CPU_THREADS)
    print("Sample index:", index)
    print("ONNX providers:", session.get_providers())

    # Numerical validation

    with torch.inference_mode():

        pytorch_output = (
            pytorch_inference().numpy()
        )

        onnx_output = onnx_inference()

    max_difference = float(
        np.max(
            np.abs(
                pytorch_output - onnx_output
            )
        )
    )

    mean_difference = float(
        np.mean(
            np.abs(
                pytorch_output - onnx_output
            )
        )
    )

    pytorch_prediction = int(
        pytorch_output.argmax(axis=1)[0]
    )

    onnx_prediction = int(
        onnx_output.argmax(axis=1)[0]
    )

    validation = {
        "sample_index": index,
        "true_label": label,
        "pytorch_prediction": pytorch_prediction,
        "onnx_prediction": onnx_prediction,
        "prediction_agreement": (
            pytorch_prediction == onnx_prediction
        ),
        "maximum_absolute_difference": (
            max_difference
        ),
        "mean_absolute_difference": (
            mean_difference
        ),
        "tolerance": TOLERANCE,
        "validation_passed": bool(
            max_difference <= TOLERANCE
            and pytorch_prediction == onnx_prediction
        )
    }

    save_json(
        validation,
        OUTPUT / "numerical_validation.json"
    )

    print("\nNumerical validation:")
    print(validation)

    if not validation["validation_passed"]:
        raise RuntimeError(
            "Numerical validation failed."
        )

    functions = {
        "PyTorch": pytorch_inference,
        "ONNX Runtime": onnx_inference
    }

    all_timings = {
        "PyTorch": [],
        "ONNX Runtime": []
    }

    raw_records = []
    round_records = []

    # Alternate runtime order between rounds

    for run in range(1, ROUNDS + 1):

        if run % 2 == 1:

            order = [
                "PyTorch",
                "ONNX Runtime"
            ]

        else:

            order = [
                "ONNX Runtime",
                "PyTorch"
            ]

        print(f"\nBenchmark round {run}/{ROUNDS}")

        for position, runtime in enumerate(
            order, 1
        ):

            timings = measure_latency(
                functions[runtime],
                warmup=WARMUP,
                repetitions=REPETITIONS
            )

            all_timings[runtime].extend(
                timings.tolist()
            )

            metrics = summarize(timings)

            round_records.append({
                "runtime": runtime,
                "round": run,
                "execution_order": position,
                **metrics
            })

            for iteration, latency in enumerate(
                timings, 1
            ):

                raw_records.append({
                    "runtime": runtime,
                    "round": run,
                    "iteration": iteration,
                    "latency_ms": latency
                })

            print(
                f"{runtime} | "
                f"Mean: {metrics['mean_ms']:.6f} ms | "
                f"P95: {metrics['p95_ms']:.6f} ms | "
                f"P99: {metrics['p99_ms']:.6f} ms"
            )

    results = []

    for runtime, timings in all_timings.items():

        metrics = summarize(timings)

        if runtime == "PyTorch":

            model_path = (
                CHECKPOINTS / "teacher_baseline.pt"
            )

        else:

            model_path = (
                CHECKPOINTS / "teacher_baseline.onnx"
            )

        metrics.update({
            "runtime": runtime,
            "model_size_bytes": (
                model_path.stat().st_size
            ),
            "cpu_threads": CPU_THREADS,
            "batch_size": 1,
            "precision": "FP32"
        })

        results.append(metrics)

    df = pd.DataFrame(results)

    baseline_latency = df.loc[
        df["runtime"] == "PyTorch",
        "mean_ms"
    ].iloc[0]

    df["speedup"] = (
        baseline_latency / df["mean_ms"]
    )

    raw_df = pd.DataFrame(raw_records)

    rounds_df = pd.DataFrame(round_records)

    df.to_csv(
        OUTPUT / "runtime_comparison.csv",
        index=False
    )

    raw_df.to_csv(
        OUTPUT / "raw_measurements.csv",
        index=False
    )

    rounds_df.to_csv(
        OUTPUT / "round_summary.csv",
        index=False
    )

    # Paired analysis using round means

    paired = rounds_df.pivot(
        index="round",
        columns="runtime",
        values="mean_ms"
    )

    paired["difference_ms"] = (
        paired["PyTorch"] -
        paired["ONNX Runtime"]
    )

    paired["onnx_speedup"] = (
        paired["PyTorch"] /
        paired["ONNX Runtime"]
    )

    differences = paired[
        "difference_ms"
    ].to_numpy()

    mean_difference_ms = float(
        differences.mean()
    )

    standard_error = float(
        differences.std(ddof=1) /
        np.sqrt(len(differences))
    )

    # Student's t critical value for 5 rounds

    t_critical = 2.776445

    margin = (
        t_critical * standard_error
    )

    ci_low = mean_difference_ms - margin
    ci_high = mean_difference_ms + margin

    if ci_low > 0:

        conclusion = (
            "ONNX Runtime shows lower mean latency "
            "in this benchmark."
        )

    elif ci_high < 0:

        conclusion = (
            "PyTorch shows lower mean latency "
            "in this benchmark."
        )

    else:

        conclusion = (
            "The confidence interval includes zero. "
            "A consistent runtime advantage "
            "was not established."
        )

    paired.to_csv(
        OUTPUT / "paired_round_comparison.csv"
    )

    summary = {
        "model": "TeacherCNN",
        "precision": "FP32",
        "device": "CPU",
        "cpu_threads": CPU_THREADS,
        "sample_index": index,
        "batch_size": 1,
        "warmup_iterations": WARMUP,
        "measured_iterations_per_round": REPETITIONS,
        "rounds": ROUNDS,
        "total_measurements": len(raw_records),
        "mean_paired_difference_ms": (
            mean_difference_ms
        ),
        "confidence_interval_95_percent": [
            ci_low,
            ci_high
        ],
        "conclusion": conclusion,
        "validation_passed": (
            validation["validation_passed"]
        )
    }

    save_json(
        summary,
        OUTPUT / "runtime_summary.json"
    )

    # Mean latency comparison

    plt.figure(figsize=(8, 5))

    plt.bar(
        df["runtime"],
        df["mean_ms"],
        color=["steelblue", "seagreen"]
    )

    plt.ylabel("Mean latency (ms)")
    plt.title("PyTorch vs ONNX Runtime")
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "mean_latency.png",
        dpi=200
    )

    plt.close()

    # Percentile comparison

    percentiles = df.set_index("runtime")[
        ["p50_ms", "p95_ms", "p99_ms"]
    ]

    ax = percentiles.T.plot(
        kind="bar",
        figsize=(10, 6),
        rot=0
    )

    ax.set_ylabel("Latency (ms)")
    ax.set_title("Runtime Latency Percentiles")

    plt.tight_layout()

    plt.savefig(
        OUTPUT / "latency_percentiles.png",
        dpi=200
    )

    plt.close()

    # Latency distribution

    plt.figure(figsize=(10, 6))

    for runtime, timings in all_timings.items():

        plt.hist(
            timings,
            bins=40,
            alpha=0.55,
            label=runtime
        )

    plt.xlabel("Latency (ms)")
    plt.ylabel("Frequency")
    plt.title("Runtime Latency Distributions")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "latency_distribution.png",
        dpi=200
    )

    plt.close()

    # Round-to-round variation

    plt.figure(figsize=(10, 6))

    for runtime in functions:

        subset = rounds_df[
            rounds_df["runtime"] == runtime
        ]

        plt.plot(
            subset["round"],
            subset["mean_ms"],
            marker="o",
            label=runtime
        )

    plt.xlabel("Benchmark round")
    plt.ylabel("Mean latency (ms)")
    plt.title("Runtime Performance Across Rounds")
    plt.xticks(range(1, ROUNDS + 1))
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "round_variation.png",
        dpi=200
    )

    plt.close()

    # Throughput comparison

    plt.figure(figsize=(8, 5))

    plt.bar(
        df["runtime"],
        df["throughput_samples_per_second"],
        color=["steelblue", "seagreen"]
    )

    plt.ylabel("Throughput (samples/sec)")
    plt.title("Runtime Throughput Comparison")
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "throughput_comparison.png",
        dpi=200
    )

    plt.close()

    print("\nFinal Runtime Comparison:")

    print(
        df[[
            "runtime",
            "mean_ms",
            "p50_ms",
            "p95_ms",
            "p99_ms",
            "throughput_samples_per_second",
            "speedup"
        ]].to_string(index=False)
    )

    print("\nPaired Round Comparison:")

    print(paired.to_string())

    print("\n95% confidence interval:")
    print(ci_low, ci_high)

    print("\nConclusion:")
    print(conclusion)

    print(
        "\nTotal measurements:",
        len(raw_records)
    )

    print(
        "\nRuntime comparison completed successfully."
    )


if __name__ == "__main__":
    main()