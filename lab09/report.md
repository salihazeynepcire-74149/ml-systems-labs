# Lab 09 – Benchmarking and Hardware Performance

## Laboratory Report

**Student:** Saliha Zeynep Cire  
**Student ID:** 74149  
**University:** Vistula University  
**Course:** Machine Learning [CII5SE039CI]  
**Laboratory:** Lab 09  

---

## 1. Introduction

The objective of this laboratory is to investigate the
performance and hardware efficiency of machine learning
systems through systematic benchmarking.

The experiments examine inference latency, latency
percentiles, throughput, batch-size scaling, CPU thread
scaling, computational performance, memory bandwidth,
energy consumption, and runtime comparison.

The pretrained TeacherCNN developed in Lab 07 and
exported to ONNX in Lab 08 is used as the primary model.

All current benchmark results were collected on the
shared experimental Apple M2 computer.

## 2. Experimental Environment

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
| Power adapter connected | Yes, at protocol verification |

### 2.1 Model Configuration

| Property | Value |
|---|---|
| Model | TeacherCNN |
| Parameters | 997,434 |
| Dataset | Fashion-MNIST |
| Training samples | 60,000 |
| Test samples | 10,000 |
| Input shape | 1 x 1 x 28 x 28 |
| Output shape | 1 x 10 |
| Previous test accuracy | 92.30% |
| Benchmark sample index | 892 |
| True sample label | 9 |

The same pretrained weights are used throughout the
inference experiments.

---

## 3. Task 1 – Benchmarking Protocol

### 3.1 Measurement Methodology

A consistent benchmarking protocol was established
before conducting performance measurements.

The following configuration was used:

- Random seed: 42.
- Default CPU threads: 4.
- Default batch size: 1.
- Warm-up iterations: 10 per round.
- Measured iterations: 100 per round.
- Independent measurement rounds: 5.
- Timing function: time.perf_counter_ns().
- Model evaluation mode: enabled.
- Gradient computation: disabled during inference.
- Model precision: FP32.
- Input preprocessing: excluded from model-only timing.

The same normalized test image was selected
deterministically for single-image inference benchmarks.

### 3.2 Performance Metrics

Mean latency represents the average duration of
an inference operation.

P50 represents the median latency.

P95 represents the latency below which approximately
95% of the measured operations complete.

P99 represents the latency below which approximately
99% of the measured operations complete.

Throughput represents the number of samples processed
per second.

The throughput calculation is:

    Throughput = Batch size / Mean latency in seconds

Speedup is calculated as:

    Speedup = Baseline latency / Optimized latency

Parallel efficiency is calculated as:

    Efficiency (%) = Speedup / Thread count x 100

### 3.3 Reproducibility

Raw measurements, per-round statistics, aggregated
results, and experimental figures are stored in the
results directory.

The benchmark utilities centralize the model loading,
sample selection, timing procedure, metric calculation,
and system information.

The laptop was connected to its power adapter before
the main performance experiments.

Background application activity and Low Power Mode
were not independently logged.

### 3.4 Previous Laboratory Measurements

Previous laboratory assignments provided reference
measurements for model accuracy, latency, and deployment.

| Laboratory | Configuration | Mean latency |
|---|---|---:|
| Lab 07 | TeacherCNN FP32 | 0.260695 ms |
| Lab 08 | PyTorch FP32, 1 thread | 0.523390 ms |
| Lab 08 | ONNX Runtime, 1 thread | 0.504180 ms |
| Lab 09 | TeacherCNN FP32, 4 threads | 0.300831 ms |

These values should not be interpreted as a controlled
speedup comparison because the measurement protocols,
thread configurations, and system conditions differ.

### 3.5 Output Files

- benchmark_protocol.md
- benchmark_utils.py
- results/protocol/system_info.json

---

## 4. Task 2 – Latency Measurement

### 4.1 Objective

The objective is to evaluate steady-state inference
latency, latency distributions, tail latency, and
cold-start overhead.

### 4.2 Experimental Configuration

- Model: TeacherCNN.
- Batch size: 1.
- CPU threads: 4.
- Warm-up iterations: 10 per round.
- Measured iterations: 100 per round.
- Number of rounds: 5.
- Total steady-state measurements: 500.

### 4.3 Results

| Metric | Result |
|---|---:|
| Mean latency | 0.300831 ms |
| P50 latency | 0.278541 ms |
| P95 latency | 0.402885 ms |
| P99 latency | 0.484115 ms |
| Standard deviation | 0.061636 ms |
| Minimum latency | 0.226625 ms |
| Maximum latency | 0.810208 ms |
| Throughput | 3,324.13 samples/s |

### 4.4 Round-by-Round Comparison

| Round | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) |
|---:|---:|---:|---:|---:|
| 1 | 0.292409 | 0.275979 | 0.396225 | 0.419634 |
| 2 | 0.323276 | 0.321375 | 0.412939 | 0.667713 |
| 3 | 0.304534 | 0.279041 | 0.417029 | 0.487262 |
| 4 | 0.292379 | 0.267021 | 0.385998 | 0.463323 |
| 5 | 0.291555 | 0.265292 | 0.395849 | 0.439399 |

### 4.5 Cold-Start Measurements

| Component | Mean duration |
|---|---:|
| Model loading | 6.213633 ms |
| First inference | 3.168192 ms |
| Total cold-start latency | 9.381825 ms |
| Steady-state inference | 0.300831 ms |

Cold-start measurements include model loading and
the first forward pass within an existing Python process.

Python interpreter startup and full application startup
are excluded.

### 4.6 Visualizations

![Latency histogram](results/latency/latency_histogram.png)

![Latency percentiles](results/latency/latency_percentiles.png)

![Round variation](results/latency/round_variation.png)

![Cold-start comparison](results/latency/cold_start_comparison.png)

### 4.7 Discussion

The model demonstrates low steady-state inference
latency on the experimental CPU.

The P99 latency is higher than the median latency,
indicating occasional slower inference operations.

Round 2 exhibits a relatively high P99 value.
Potential explanations include CPU scheduling,
background activity, and temporary system load.

Cold-start latency is substantially higher than
steady-state inference latency.

For latency-sensitive applications, keeping the model
loaded in memory may reduce initialization overhead.

---

## 5. Task 3 – Throughput and Batch Size

### 5.1 Objective

The objective is to investigate how batch size affects
throughput, batch latency, processing time per sample,
and scaling efficiency.

### 5.2 Experimental Configuration

Eight batch sizes were evaluated:

    1, 2, 4, 8, 16, 32, 64, 128

The number of CPU threads was fixed at four.

Each configuration used five rounds of 100 timed
operations, producing 4,000 measurements.

Repeated copies of the same normalized image were
used to construct the input batches.

Data loading and input construction were excluded
from the timed operations.

### 5.3 Results

| Batch | Mean latency (ms) | P95 (ms) | Throughput (samples/s) | Time/sample (ms) | Speedup |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.417072 | 0.844888 | 2397.67 | 0.417072 | 1.000 |
| 2 | 0.895760 | 1.820843 | 2232.74 | 0.447880 | 0.931 |
| 4 | 0.905791 | 1.378189 | 4416.03 | 0.226448 | 1.842 |
| 8 | 1.207949 | 1.689552 | 6622.80 | 0.150994 | 2.762 |
| 16 | 2.986624 | 3.980626 | 5357.22 | 0.186664 | 2.234 |
| 32 | 4.845563 | 6.033994 | 6603.98 | 0.151424 | 2.754 |
| 64 | 7.905723 | 8.823729 | 8095.40 | 0.123527 | 3.376 |
| 128 | 14.748448 | 19.234483 | 8678.88 | 0.115222 | 3.620 |

### 5.4 Scaling Efficiency

| Batch size | Efficiency |
|---:|---:|
| 1 | 100.00% |
| 2 | 46.56% |
| 4 | 46.05% |
| 8 | 34.53% |
| 16 | 13.96% |
| 32 | 8.61% |
| 64 | 5.28% |
| 128 | 2.83% |

Efficiency is defined relative to an ideal linear
increase in throughput with batch size.

### 5.5 Visualizations

![Throughput](results/throughput/throughput_vs_batch_size.png)

![Batch latency](results/throughput/batch_latency.png)

![Latency per sample](results/throughput/latency_per_sample.png)

![Throughput speedup](results/throughput/throughput_speedup.png)

![Batch efficiency](results/throughput/batch_efficiency.png)

### 5.6 Discussion

Batch size 128 achieved the maximum observed
throughput of 8,678.88 samples per second.

This corresponds to approximately 3.62 times the
batch-size-one throughput in this experiment.

However, increasing batch size also increases
the latency of an individual batch.

The results demonstrate diminishing throughput
returns at larger batch sizes.

Performance decreases at batch sizes 2 and 16,
showing that scaling is not strictly monotonic.

Possible contributing factors include kernel
selection, scheduling, cache behavior, and
measurement variability.

The true saturation point was not established
because batch size 128 was the largest tested value.

For real-time applications, smaller batches may
be preferable because they reduce request latency.

For offline processing, larger batches can improve
overall processing throughput.

---

## 6. Task 4 – CPU Thread Scaling

### 6.1 Objective

The objective is to evaluate CPU thread scaling
and compare measured speedup with ideal linear speedup.

### 6.2 Experimental Configuration

The following thread counts were tested:

    1, 2, 4, 8

The maximum available CPU core count was eight,
so an additional identical maximum-thread
configuration was unnecessary.

Inter-operation parallelism was limited to one thread.

The batch size was fixed at one.

A total of 2,000 inference measurements were recorded.

### 6.3 Results

| Threads | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Throughput |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.301887 | 0.297292 | 0.343045 | 0.406717 | 3312.50 |
| 2 | 0.461674 | 0.284062 | 0.302302 | 4.361950 | 2166.03 |
| 4 | 0.309896 | 0.250812 | 0.389620 | 1.408590 | 3226.89 |
| 8 | 0.306835 | 0.302646 | 0.339531 | 0.377037 | 3259.08 |

### 6.4 Speedup and Parallel Efficiency

| Threads | Measured speedup | Ideal speedup | Efficiency |
|---:|---:|---:|---:|
| 1 | 1.000000 | 1 | 100.00% |
| 2 | 0.653896 | 2 | 32.69% |
| 4 | 0.974156 | 4 | 24.35% |
| 8 | 0.983874 | 8 | 12.30% |

### 6.5 Visualizations

![Thread latency](results/thread_scaling/latency_vs_threads.png)

![Thread throughput](results/thread_scaling/throughput_vs_threads.png)

![CPU speedup](results/thread_scaling/cpu_speedup.png)

![Parallel efficiency](results/thread_scaling/parallel_efficiency.png)

### 6.6 Discussion

One CPU thread achieved the lowest observed mean
latency for the tested single-image workload.

Four threads achieved the lowest median latency,
while eight threads achieved the lowest P99 latency.

The two-thread configuration exhibited substantial
tail latency, which increased its mean latency.

Increasing the number of threads did not produce
a linear improvement in performance.

Potential explanations include:

- Thread management overhead.
- Synchronization overhead.
- Limited parallelism in small workloads.
- Shared cache and memory resources.
- Heterogeneous CPU core architecture.
- Operating system scheduling.

These factors are plausible explanations, but
hardware performance counters were not collected
to establish their individual contributions.

The results do not demonstrate that one thread
is universally optimal for all workloads.

---

## 7. Task 5 – Compute and Memory Bandwidth

### 7.1 Objective

The objective is to estimate computational throughput
and effective memory bandwidth using synthetic
hardware benchmarks.

### 7.2 Matrix Multiplication Methodology

Square FP32 matrices of the following sizes
were evaluated:

    128, 256, 512, 1024, 2048

The approximate number of floating-point operations
for matrix multiplication is:

    FLOPs = 2 x N^3

Computational throughput is calculated as:

    GFLOPS = FLOPs / Execution time in seconds / 10^9

Output tensors were allocated before timing.

### 7.3 Matrix Multiplication Results

| Matrix size | Mean latency (ms) | GFLOPS | Arithmetic intensity | Empirical efficiency |
|---:|---:|---:|---:|---:|
| 128 | 0.005511 | 761.08 | 21.33 | 57.79% |
| 256 | 0.033457 | 1002.92 | 42.67 | 76.15% |
| 512 | 0.203821 | 1317.02 | 85.33 | 100.00% |
| 1024 | 1.799330 | 1193.49 | 170.67 | 90.62% |
| 2048 | 18.255758 | 941.07 | 341.33 | 71.45% |

The maximum observed computational throughput
was 1,317.02 GFLOPS for the 512 x 512 matrix.

This measured value is used as the empirical
compute reference.

It is not the theoretical hardware peak.

### 7.4 Memory Bandwidth Methodology

Vector addition was used to estimate effective
memory bandwidth.

For two FP32 input vectors and one output vector,
the nominal memory traffic is:

    Bytes transferred = 3 x 4 x N

Effective bandwidth is calculated as:

    Bandwidth = Bytes transferred / Time / 10^9

This calculation estimates algorithmic memory traffic,
not directly measured physical DRAM traffic.

### 7.5 Memory Bandwidth Results

| Vector size | Working set (MB) | Latency (ms) | Bandwidth (GB/s) |
|---:|---:|---:|---:|
| 100,000 | 1.2 | 0.018787 | 63.87 |
| 1,000,000 | 12 | 0.094655 | 126.78 |
| 5,000,000 | 60 | 0.943045 | 63.62 |
| 10,000,000 | 120 | 2.006688 | 59.80 |
| 20,000,000 | 240 | 3.882228 | 61.82 |

Apple specifies a unified memory bandwidth
of 100 GB/s for the M2 system-on-chip.

The largest working sets produced effective
bandwidth measurements of approximately 60–62 GB/s.

The maximum large-vector bandwidth was 61.82 GB/s,
approximately 61.82% of the published SoC bandwidth.

The 12 MB working set produced an effective
bandwidth higher than the published DRAM reference.

This is consistent with possible cache effects
and does not demonstrate that physical DRAM
bandwidth exceeded its specification.

### 7.6 Empirical Roofline Analysis

Arithmetic intensity describes the ratio of
floating-point operations to memory traffic.

For matrix multiplication:

    Arithmetic intensity = N / 6

For FP32 vector addition:

    Arithmetic intensity = 1 / 12 FLOPs per byte

The empirical roofline model uses:

- Compute reference: 1,317.02 GFLOPS.
- Memory reference: 61.82 GB/s.
- Ridge point: 21.304 FLOPs per byte.

The ridge point is calculated as:

    Ridge point = Compute reference / Memory reference

Operations with arithmetic intensity below the
ridge point are classified as memory-bound candidates.

Operations above the ridge point are classified
as compute-bound candidates.

| Operation | Estimated classification |
|---|---|
| Matrix multiplication, N=128 | Compute-bound candidate |
| Matrix multiplication, N=256 | Compute-bound candidate |
| Matrix multiplication, N=512 | Compute-bound candidate |
| Matrix multiplication, N=1024 | Compute-bound candidate |
| Matrix multiplication, N=2048 | Compute-bound candidate |
| Vector addition | Memory-bound candidate |

The smallest matrix is very close to the estimated
ridge point, making its classification uncertain.

### 7.7 Visualizations

![Compute performance](results/hardware/compute_performance.png)

![Matrix latency](results/hardware/matrix_latency.png)

![Memory bandwidth](results/hardware/memory_bandwidth.png)

![Compute efficiency](results/hardware/compute_efficiency.png)

![Roofline analysis](results/hardware/roofline_analysis.png)

### 7.8 Discussion

Matrix multiplication has relatively high arithmetic
intensity because matrix elements can be reused
across many arithmetic operations.

Vector addition performs little computation
relative to the amount of data accessed.

The empirical roofline model illustrates the
relationship between computational throughput
and effective memory bandwidth.

An official comparable CPU FP32 theoretical peak
was not established for the Apple M2 platform.

Therefore, the compute efficiency values are
relative to the maximum observed benchmark result,
not to the manufacturer's theoretical CPU peak.

Optimized numerical libraries may use specialized
matrix computation hardware.

Actual hardware instruction usage was not measured.

The roofline classifications are approximate because
physical memory traffic, cache misses, and hardware
performance counters were not measured.

A total of 5,000 timed hardware operations
were recorded.

---

## 8. Task 6 – Energy Measurement

### 8.1 Objective

The objective is to estimate the energy consumption
and carbon emissions of training and inference workloads.

CodeCarbon was used to estimate energy consumption
in offline mode.

### 8.2 Experimental Configuration

- Country: Poland.
- Tracking mode: machine.
- Power measurement interval: 1 second.
- CPU threads: 4.
- Training workload: one fine-tuning epoch.
- Training batch size: 64.
- Training samples: 60,000.
- Inference workload: 50,000 forward passes.
- Inference batch size: 1.

The pretrained checkpoint was loaded separately
for each workload.

The training experiment did not overwrite
the original model checkpoint.

### 8.3 Results

| Metric | Training | Inference |
|---|---:|---:|
| Duration (s) | 29.073861 | 12.397749 |
| Processed samples | 60,000 | 50,000 |
| Estimated energy (J) | 1092.975436 | 570.033687 |
| Energy per sample (mJ) | 18.216257 | 11.400674 |
| Estimated average power (W) | 37.593062 | 45.978804 |
| Estimated emissions (g CO2eq) | 0.178701 | 0.093201 |

The additional training epoch produced:

- Training accuracy: 99.24%.
- Training loss: 0.0229096.

### 8.4 Energy Calculations

Energy conversion:

    Energy (J) = Energy (kWh) x 3,600,000

Energy per sample:

    Energy/sample (mJ) = Energy (J) x 1000 / Samples

Average power:

    Power (W) = Energy (J) / Duration (s)

### 8.5 Visualizations

![Energy comparison](results/energy/energy_comparison.png)

![Energy per sample](results/energy/energy_per_sample.png)

![Power comparison](results/energy/power_comparison.png)

![Carbon emissions](results/energy/emissions_comparison.png)

### 8.6 Discussion

The inference workload produced a lower estimated
total energy consumption and lower estimated
energy consumption per processed sample.

The training workload includes forward propagation,
backpropagation, parameter updates, and data loading.

The inference workload contains repeated forward
passes without gradient computation.

However, the workloads use different batch sizes
and durations, so the results do not represent
a controlled comparison of individual operations.

The CodeCarbon logs reported that direct CPU energy
tracking was unavailable and CPU-load-based
estimation was used.

The physical CPU detection procedure also
reported a fallback because the Linux lscpu
utility was unavailable on macOS.

Consequently, the estimated average power and energy
values must not be interpreted as verified physical
power measurements.

Machine-level tracking may include background activity.

The reported emissions depend on the regional
carbon intensity model used by CodeCarbon.

No external power meter was used.

---

## 9. Task 7 – Runtime Comparison

### 9.1 Objective

The objective is to compare PyTorch and ONNX Runtime
under equivalent model-only inference conditions.

### 9.2 Experimental Configuration

Both runtimes used:

- The same TeacherCNN model weights.
- FP32 precision.
- CPU execution.
- One intra-operation CPU thread.
- One inter-operation thread.
- Batch size 1.
- Test sample index 892.
- Ten warm-up iterations per round.
- One hundred timed iterations per round.
- Five measurement rounds.

ONNX Runtime used the CPUExecutionProvider with
graph optimization enabled.

Runtime execution order was alternated across
rounds to reduce systematic ordering bias.

### 9.3 Numerical Validation

| Property | Result |
|---|---|
| True class | 9 |
| PyTorch prediction | 9 |
| ONNX prediction | 9 |
| Prediction agreement | True |
| Maximum absolute difference | 3.814697e-06 |
| Mean absolute difference | 1.931191e-06 |
| Numerical tolerance | 1e-4 |
| Validation | Passed |

The output differences were below the selected
numerical tolerance.

This confirms agreement for the selected sample.

The full test dataset was evaluated separately
during the previous ONNX export experiment in Lab 08.

### 9.4 Runtime Performance Results

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| Mean latency (ms) | 0.303355 | 0.304621 |
| P50 latency (ms) | 0.290250 | 0.297188 |
| P95 latency (ms) | 0.357375 | 0.342604 |
| P99 latency (ms) | 0.498380 | 0.392749 |
| Throughput (samples/s) | 3296.46 | 3282.76 |
| Mean latency speedup | 1.000000 | 0.995844 |

A total of 1,000 timed inference measurements
were collected.

### 9.5 Round-by-Round Comparison

| Round | PyTorch (ms) | ONNX Runtime (ms) | ONNX speedup |
|---:|---:|---:|---:|
| 1 | 0.316227 | 0.308780 | 1.024118 |
| 2 | 0.302405 | 0.309575 | 0.976840 |
| 3 | 0.287152 | 0.298643 | 0.961520 |
| 4 | 0.299261 | 0.295699 | 1.012046 |
| 5 | 0.311733 | 0.310410 | 1.004260 |

### 9.6 Statistical Analysis

The paired differences between the five round means
were evaluated using a Student's t confidence interval.

The difference was defined as:

    Difference = PyTorch latency - ONNX latency

The approximate 95% confidence interval was:

    [-0.0109904, 0.0084585] ms

The confidence interval includes zero.

Therefore, a consistent mean-latency advantage
for either runtime was not established.

The analysis is exploratory because it uses only
five paired measurement rounds.

### 9.7 Visualizations

![Runtime mean latency](results/runtime_comparison/mean_latency.png)

![Runtime percentiles](results/runtime_comparison/latency_percentiles.png)

![Runtime distributions](results/runtime_comparison/latency_distribution.png)

![Runtime variation](results/runtime_comparison/round_variation.png)

![Runtime throughput](results/runtime_comparison/throughput_comparison.png)

### 9.8 Discussion

PyTorch achieved slightly lower mean and median latency.

ONNX Runtime achieved lower P95 and P99 latency.

The mean performance difference was small compared
with the observed measurement variation.

ONNX Runtime may offer useful deployment portability
and graph optimization capabilities, but it does not
automatically guarantee faster inference.

The runtime should be selected based on measured
performance and application deployment requirements.

---

## 10. Consolidated Results

| Experiment | Key result |
|---|---|
| Model-only inference | 0.300831 ms mean latency |
| Tail latency | 0.484115 ms P99 |
| Cold-start | 9.381825 ms |
| Maximum throughput | 8678.88 samples/s |
| Best tested batch size | 128 |
| Throughput speedup | 3.619715x |
| Best mean-latency thread count | 1 |
| Maximum observed compute performance | 1317.02 GFLOPS |
| Large-vector bandwidth | 61.82 GB/s |
| Empirical roofline ridge point | 21.304 FLOPs/byte |
| Estimated training energy/sample | 18.22 mJ |
| Estimated inference energy/sample | 11.40 mJ |
| PyTorch mean latency | 0.303355 ms |
| ONNX Runtime mean latency | 0.304621 ms |
| Numerical validation | Passed |
| Consistent runtime advantage | Not established |

### 10.1 Measurement Summary

| Experiment | Timed measurements |
|---|---:|
| Latency | 500 |
| Throughput | 4,000 |
| CPU thread scaling | 2,000 |
| Hardware benchmarking | 5,000 |
| Runtime comparison | 1,000 |
| Total | 12,500 |

The five cold-start measurements and the
energy-tracking workloads are additional experiments
and are not included in the steady-state total.

---

## 11. Deployment Recommendations

### 11.1 Real-Time Applications

Use small batch sizes to minimize individual
request latency.

Keep the model initialized in memory when possible.

Monitor P95 and P99 latency rather than relying
only on average latency.

### 11.2 Offline Batch Processing

Larger batch sizes can improve overall throughput.

Batch size 128 achieved the highest observed
throughput in this experiment.

The appropriate batch size should also consider
memory consumption and acceptable batch latency.

### 11.3 CPU Configuration

One thread is a reasonable starting configuration
for the tested single-image workload.

Thread counts should be benchmarked again when
the model architecture, batch size, or hardware changes.

### 11.4 Runtime Selection

PyTorch is suitable for research and development.

ONNX Runtime is useful for portable model deployment.

Neither runtime demonstrated a consistent
mean-latency advantage in this experiment.

### 11.5 Energy Efficiency

Energy consumption should be considered alongside
accuracy, latency, throughput, and model size.

Future experiments should use hardware-supported
energy tracking or an external power meter
where available.

---

## 12. Limitations

The main limitations of this laboratory are:

1. All measurements were collected on one shared
   experimental Apple M2 computer.

2. Performance can be affected by scheduling,
   temperature, background applications, and
   operating system activity.

3. Background activity and Low Power Mode were
   not independently recorded.

4. The inference workload repeatedly uses a
   fixed Fashion-MNIST test sample.

5. Batch throughput excludes data loading,
   preprocessing, and batch construction.

6. Cold-start measurements exclude complete
   Python process and application startup.

7. The true batch-size saturation point was
   not established beyond batch size 128.

8. The official comparable CPU FP32 theoretical
   peak was not established.

9. Effective bandwidth can include cache effects
   and differs from measured physical DRAM traffic.

10. Roofline classifications are approximate.

11. CodeCarbon uses estimated energy values and
    reported CPU tracking fallback warnings.

12. Training and inference energy workloads have
    different batch sizes and measurement scopes.

13. Runtime statistical analysis is based on
    only five paired rounds.

14. Lab 09 numerical validation covers one
    selected sample, while full test-set validation
    was performed previously in Lab 08.

---

## 13. Conclusion

This laboratory investigated the performance
and hardware efficiency of a pretrained
Fashion-MNIST convolutional neural network.

The results demonstrate that low inference latency
does not necessarily imply maximum throughput,
and that increasing CPU threads does not
automatically improve small-workload performance.

Batch size 128 achieved the highest observed
throughput, while one CPU thread achieved the
lowest mean latency in the thread-scaling experiment.

Synthetic hardware benchmarks demonstrated the
difference between arithmetic-intensive matrix
multiplication and memory-intensive vector addition.

CodeCarbon provided estimated energy and carbon
emission values for training and inference workloads.

The comparison between PyTorch and ONNX Runtime
showed numerical agreement and similar mean latency.

No consistent mean-latency advantage was established
between the two runtimes.

The laboratory highlights the importance of controlled
measurement protocols, repeated experiments,
latency percentiles, hardware-aware optimization,
and transparent reporting of limitations.

All seven planned experimental tasks were performed,
producing 12,500 steady-state timed measurements,
additional cold-start measurements, energy estimates,
CSV result files, JSON summaries, and visualizations.

---

## 14. References

1. Vistula University. Lab Manual – Lab 09.

2. Vijay Janapa Reddi. Introduction to Machine
   Learning Systems: Principles and Practices
   of Engineering Artificially Intelligent Systems.
   Chapter 12.

3. PyTorch Documentation.
   https://pytorch.org/docs/

4. ONNX Runtime Documentation.
   https://onnxruntime.ai/docs/

5. CodeCarbon Documentation.
   https://codecarbon.io/

6. Fashion-MNIST Dataset.
   https://github.com/zalandoresearch/fashion-mnist

7. Apple. Apple unveils M2 with breakthrough
   performance and capabilities.
   https://www.apple.com/newsroom/2022/06/apple-unveils-m2-with-breakthrough-performance-and-capabilities/