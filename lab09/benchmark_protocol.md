# Benchmarking Protocol – Lab 09

## Student Information

- Student: Saliha Zeynep Cire
- Student ID: 74149
- Course: Machine Learning [CII5SE039CI]
- University: Vistula University

## 1. Objective

The objective is to evaluate machine learning inference
performance, throughput, hardware efficiency, memory
bandwidth, and energy consumption.

## 2. Experimental Environment

- Hardware: Apple M2
- CPU cores: 8
- Device: CPU
- Python: 3.11.8
- PyTorch: 2.15.0
- ONNX Runtime: 1.32.0
- CodeCarbon: 3.3.3

## 3. Model and Dataset

- Model: TeacherCNN
- Parameters: 997,434
- Precision: FP32
- Dataset: Fashion-MNIST
- Input shape: 1 x 1 x 28 x 28
- Output classes: 10
- Random seed: 42

## 4. Measurement Configuration

- Warm-up iterations: 10
- Measured iterations: 100 per round
- Benchmark rounds: 5
- Default batch size: 1
- Default CPU threads: 4
- Timing function: time.perf_counter_ns()
- Evaluation mode: model.eval()
- Gradient computation: Disabled
- Input preprocessing: Excluded from model-only latency

## 5. Performance Metrics

- Mean latency
- P50 latency
- P95 latency
- P99 latency
- Standard deviation
- Throughput in samples per second
- Cold-start latency
- CPU scaling efficiency
- Computational performance in GFLOPS
- Memory bandwidth in GB/s
- Estimated energy consumption
- Estimated carbon emissions

## 6. Experimental Variables

Batch sizes:

1, 2, 4, 8, 16, 32, 64, 128

CPU thread counts:

1, 2, 4, 8, maximum available

Matrix multiplication sizes:

128, 256, 512, 1024, 2048

Inference runtimes:

- PyTorch
- ONNX Runtime

## 7. Benchmarking Checklist

- [ ] Connect the laptop to its power adapter.
- [ ] Close unnecessary background applications.
- [ ] Disable Low Power Mode.
- [ ] Record hardware and software information.
- [ ] Set the random seed.
- [ ] Use identical inputs for runtime comparisons.
- [ ] Separate cold-start and steady-state measurements.
- [ ] Perform warm-up iterations.
- [ ] Repeat measurements.
- [ ] Save raw experimental results.
- [ ] Report measurement limitations.

## 8. Limitations

Performance measurements may be influenced by
background processes, CPU scheduling, temperature,
and runtime implementation.

CodeCarbon provides estimated energy consumption
rather than direct physical power measurements.

All performance measurements will be collected
on the current experimental machine.