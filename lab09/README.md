# Lab 09 – Benchmarking and Hardware Performance

## Student Information

| Information | Details |
|---|---|
| Student | Saliha Zeynep Cire |
| Student ID | 74149 |
| University | Vistula University |
| Course | Machine Learning [CII5SE039CI] |
| Laboratory | Lab 09 |

## Overview

This laboratory investigates machine learning inference
performance, latency distributions, throughput, CPU
thread scaling, computational performance, memory
bandwidth, energy consumption, and runtime efficiency.

The experiments use the pretrained Fashion-MNIST
TeacherCNN from the previous laboratory assignments.

## Experimental Environment

| Component | Configuration |
|---|---|
| Processor | Apple M2 |
| CPU cores | 8 |
| Memory | 8 GiB |
| Operating system | macOS 26.6.2 |
| Architecture | ARM64 |
| Python | 3.11.8 |
| PyTorch | 2.15.0 |
| ONNX Runtime | 1.32.0 |
| CodeCarbon | 3.3.3 |
| Device | CPU |
| Precision | FP32 |
| Random seed | 42 |

## Model

- Architecture: TeacherCNN
- Parameters: 997,434
- Dataset: Fashion-MNIST
- Training samples: 60,000
- Test samples: 10,000
- Input dimensions: 1 x 28 x 28
- Output classes: 10
- Previous baseline test accuracy: 92.30%

## Completed Tasks

- [x] Task 1 – Benchmarking Protocol
- [x] Task 2 – Latency Measurement
- [x] Task 3 – Throughput and Batch Size
- [x] Task 4 – CPU Thread Scaling
- [x] Task 5 – Compute and Memory Bandwidth
- [x] Task 6 – Energy Measurement
- [x] Task 7 – Runtime Comparison

## Benchmarking Protocol

The experiments use 10 warm-up iterations,
100 measured iterations per round, and five rounds
for each timed configuration.

The same normalized test image, index 892, is used
for single-image inference measurements.

All latency measurements exclude dataset loading
and model initialization unless explicitly stated.

See [Benchmarking Protocol](benchmark_protocol.md).

## Key Results

| Metric | Result |
|---|---:|
| Mean inference latency | 0.300831 ms |
| P50 latency | 0.278541 ms |
| P95 latency | 0.402885 ms |
| P99 latency | 0.484115 ms |
| Mean cold-start latency | 9.381825 ms |
| Maximum throughput | 8,678.88 samples/s |
| Best tested batch size | 128 |
| Throughput speedup | 3.619715x |
| Best thread count by mean latency | 1 |
| Maximum observed compute performance | 1,317.02 GFLOPS |
| Large-vector bandwidth | 61.82 GB/s |
| Estimated training energy per sample | 18.22 mJ |
| Estimated inference energy per sample | 11.40 mJ |
| PyTorch mean latency | 0.303355 ms |
| ONNX Runtime mean latency | 0.304621 ms |
| Total steady-state timed measurements | 12,500 |

## Task 2 – Latency Measurement

The experiment measures steady-state inference
latency, percentile statistics, and model loading
and first-inference latency.

![Latency distribution](results/latency/latency_histogram.png)

[Detailed results](results/latency/latency_summary.csv)

## Task 3 – Throughput

Eight batch sizes from 1 to 128 were evaluated.
Batch size 128 achieved the highest observed
throughput.

The benchmark uses repeated copies of the same
input image and excludes preprocessing.

![Throughput](results/throughput/throughput_vs_batch_size.png)

[Detailed results](results/throughput/throughput_comparison.csv)

## Task 4 – CPU Thread Scaling

The model was tested using 1, 2, 4, and 8 CPU
threads.

One thread achieved the lowest observed mean
latency for batch size 1. Increasing the thread
count did not produce linear speedup.

![CPU scaling](results/thread_scaling/cpu_speedup.png)

[Detailed results](results/thread_scaling/thread_scaling_comparison.csv)

## Task 5 – Hardware Performance

Matrix multiplication and vector addition were
used to estimate computational performance and
effective memory bandwidth.

The maximum observed matrix multiplication
performance was 1,317.02 GFLOPS.

The large-vector bandwidth reference was
61.82 GB/s.

![Compute performance](results/hardware/compute_performance.png)

![Memory bandwidth](results/hardware/memory_bandwidth.png)

![Roofline analysis](results/hardware/roofline_analysis.png)

[Matrix results](results/hardware/matrix_multiplication.csv)

[Memory results](results/hardware/memory_bandwidth.csv)

## Task 6 – Energy Measurement

CodeCarbon was used to estimate energy consumption
and carbon emissions for one fine-tuning epoch and
50,000 inference operations.

| Workload | Training | Inference |
|---|---:|---:|
| Samples | 60,000 | 50,000 |
| Duration (s) | 29.07 | 12.40 |
| Estimated energy (J) | 1,092.98 | 570.03 |
| Energy per sample (mJ) | 18.22 | 11.40 |
| Estimated emissions (g CO2eq) | 0.178701 | 0.093201 |

![Energy per sample](results/energy/energy_per_sample.png)

[Detailed results](results/energy/energy_comparison.csv)

## Task 7 – Runtime Comparison

PyTorch and ONNX Runtime were evaluated using
the same FP32 model, input image, batch size,
thread count, warm-up iterations, and measurement
protocol.

Both runtimes correctly predicted class 9.

The maximum absolute output difference was
3.814697e-06, below the tolerance of 1e-4.

The paired 95% confidence interval for the
mean latency difference includes zero.
A consistent runtime performance advantage
was not established.

![Runtime comparison](results/runtime_comparison/mean_latency.png)

[Detailed results](results/runtime_comparison/runtime_comparison.csv)

## Project Structure

```text
lab09/
├── README.md
├── report.md
├── benchmark_protocol.md
├── requirements.txt
├── .gitignore
├── models.py
├── dataset.py
├── benchmark_utils.py
├── latency_benchmark.py
├── throughput_benchmark.py
├── thread_scaling.py
├── hardware_benchmark.py
├── energy_benchmark.py
├── runtime_comparison.py
├── checkpoints/
│   ├── teacher_baseline.pt
│   └── teacher_baseline.onnx
└── results/
    ├── protocol/
    ├── latency/
    ├── throughput/
    ├── thread_scaling/
    ├── hardware/
    ├── energy/
    └── runtime_comparison/
```

## Installation

Python 3.11 is recommended.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The Fashion-MNIST dataset can be downloaded
through the dataset loader.

## Reproducing the Experiments

Run the following scripts from the lab09 directory:

```bash
python benchmark_utils.py
python latency_benchmark.py
python throughput_benchmark.py
python thread_scaling.py
python hardware_benchmark.py
python energy_benchmark.py
python runtime_comparison.py
```

Results are saved automatically in the corresponding
subdirectories of the results folder.

## Limitations

- Measurements depend on hardware, operating system,
  temperature, scheduling, and background activity.
- Cold-start measurements exclude Python process startup.
- Batch-size measurements use repeated input images.
- The maximum tested batch size is not necessarily
  the true throughput saturation point.
- The official CPU FP32 theoretical peak was not
  established. An empirical compute reference is used.
- Effective memory bandwidth may include cache effects.
- Roofline classifications are approximate.
- CodeCarbon estimates energy consumption using
  machine-level tracking and CPU load information.
- No external power meter was used.
- Runtime conclusions are based on five paired rounds.
- Results were collected on a shared experimental Mac.

## References

- Lab Manual – Lab 09, Vistula University.
- Introduction to Machine Learning Systems,
  Vijay Janapa Reddi, Chapter 12.
- PyTorch: https://pytorch.org/
- ONNX Runtime: https://onnxruntime.ai/
- CodeCarbon: https://codecarbon.io/
- Fashion-MNIST: https://github.com/zalandoresearch/fashion-mnist
- Apple M2 specifications:
  https://www.apple.com/newsroom/2022/06/apple-unveils-m2-with-breakthrough-performance-and-capabilities/