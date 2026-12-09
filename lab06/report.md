# Lab 06 – Experimental Report

## Student Information

- Student: Saliha Zeynep Cire
- Student ID: 74149
- Course: Machine Learning [CII5SE039CI]
- University: Vistula University

## 1. Objective

The objective of this laboratory is to develop a reproducible
machine learning training pipeline and investigate the effects
of system configuration, batch size, optimizers, learning rate
schedulers, gradient accumulation, and checkpoint recovery.

## 2. Experimental Environment

- Hardware: Apple MacBook Air M2
- Operating system: macOS
- Python: 3.11
- Framework: PyTorch
- Experiment tracking: MLflow
- Device: CPU
- CPU threads: 4
- Random seed: 42
- Dataset: Fashion-MNIST
- Model: SalihaCNN
- Model parameters: 313,130

The dataset was divided into 54,000 training samples,
6,000 validation samples, and 10,000 test samples.

## 3. Task 1 – Reproducible Training Pipeline

A YAML-driven training pipeline was implemented to manage
model configuration, dataset preparation, optimizer settings,
random seeds, checkpoint saving, and experiment tracking.

### Baseline Results

| Metric | Value |
|---|---:|
| Epochs | 5 |
| Batch size | 64 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Best validation accuracy | 90.83% |
| Test accuracy | 90.34% |
| Test loss | 0.265528 |
| Training duration | 77.35 seconds |
| Model size | 1,255,927 bytes |

![Baseline accuracy](results/Lab06_Training_Pipeline_74149/accuracy_curve.png)

![Baseline loss](results/Lab06_Training_Pipeline_74149/loss_curve.png)

The baseline results demonstrate successful model training
with reproducible configurations and recorded MLflow metrics.

## 4. Task 2 – Training Performance Profiling

PyTorch Profiler was used to investigate CPU operations
during 20 training batches following five warm-up batches.

The most expensive individual operation was
aten::convolution_backward, accounting for 34.79%
of the recorded self CPU time.

Continuous profiling of an entire epoch caused excessive
memory consumption. Therefore, full epoch phase timing
was measured separately using time.perf_counter().

All 844 training batches were included in the phase timing.

| Training Phase | Duration (s) | Percentage |
|---|---:|---:|
| Data loading | 2.1490 | 14.10% |
| Forward pass | 4.1174 | 27.02% |
| Backward pass | 8.2500 | 54.13% |
| Optimizer step | 0.7235 | 4.75% |

Total epoch wall time: 15.2424 seconds.

![Phase breakdown](results/full_epoch_profile/phase_breakdown.png)

The backward pass was the main computational bottleneck,
accounting for more than half of the measured phase time.

The full epoch timing and detailed PyTorch profiling are
separate measurements and should not be interpreted as
a continuous full epoch PyTorch trace.

## 5. Task 3 – DataLoader Performance

The number of DataLoader workers was varied to investigate
the effects of multiprocessing on data loading performance.

Each configuration was measured three times.

| Workers | Mean Duration (s) | Throughput (samples/s) |
|---:|---:|---:|
| 0 | 1.854 | 29130.63 |
| 1 | 5.664 | 9600.51 |
| 2 | 6.753 | 8068.21 |
| 4 | 10.525 | 5133.39 |
| 8 | 21.359 | 2528.65 |

![Worker throughput](results/dataloader_benchmark/worker_throughput.png)

![Worker duration](results/dataloader_benchmark/worker_duration.png)

The best configuration was num_workers=0.

For this dataset and macOS environment, multiprocessing
overhead appears to outweigh the benefits of parallel loading.
Worker startup and shutdown were included in the measurements.

## 6. Task 4 – Batch Size Study

Five batch sizes were evaluated using the same model,
dataset, random seed, optimizer, and five-epoch budget.

| Batch Size | Test Accuracy | Throughput (samples/s) | Peak RSS (MiB) |
|---:|---:|---:|---:|
| 32 | 91.34% | 3409.49 | 622.77 |
| 64 | 90.34% | 3586.14 | 640.13 |
| 128 | 89.82% | 3793.39 | 718.50 |
| 256 | 89.25% | 3764.91 | 771.89 |
| 512 | 88.47% | 3754.08 | 805.19 |

![Batch throughput](results/batch_size_study/throughput.png)

![Batch memory](results/batch_size_study/memory.png)

![Validation accuracy](results/batch_size_study/accuracy.png)

Batch size 32 achieved the highest test accuracy among
the tested batch sizes.

Batch size 128 achieved the highest training throughput.

Larger batch sizes increased measured peak memory usage
and reduced accuracy under the fixed five-epoch budget.

Peak memory represents approximate process RSS sampled
at 50-millisecond intervals.

## 7. Task 5 – Optimizer and Learning Rate Scheduler

SGD with momentum and Adam were compared using three
learning rate schedulers.

All experiments used a batch size of 64 and 10 epochs.

### Configuration

- SGD learning rate: 0.01
- SGD momentum: 0.9
- Adam learning rate: 0.001
- StepLR step size: 3
- StepLR gamma: 0.5
- CosineAnnealingLR T_max: 10
- ReduceLROnPlateau factor: 0.5
- ReduceLROnPlateau patience: 2

### Results

| Optimizer | Scheduler | Best Validation Accuracy | Test Accuracy |
|---|---|---:|---:|
| SGD | StepLR | 91.57% | 91.48% |
| SGD | CosineAnnealingLR | 91.82% | 91.46% |
| SGD | ReduceLROnPlateau | 92.30% | 91.76% |
| Adam | StepLR | 92.22% | 92.10% |
| Adam | CosineAnnealingLR | 92.43% | 92.00% |
| Adam | ReduceLROnPlateau | 92.33% | 92.01% |

![Training loss](results/optimizer_scheduler_study/train_loss_comparison.png)

![Validation accuracy](results/optimizer_scheduler_study/val_accuracy_comparison.png)

![Learning rate](results/optimizer_scheduler_study/learning_rate_comparison.png)

Adam combined with CosineAnnealingLR achieved the highest
validation accuracy of 92.43%.

Adam with StepLR achieved the highest observed test accuracy
of 92.10%.

The preferred configuration was selected based on validation
accuracy rather than test accuracy.

Different initial learning rates were used for the two
optimizers. Therefore, the results compare complete
configurations rather than isolating the optimizer effect.

## 8. Task 6 – Gradient Accumulation

Gradient accumulation was implemented using a micro-batch
size of 64 and four accumulation steps.

The nominal effective batch size was:

Effective batch size = 64 x 4 = 256

Gradients were normalized by the number of samples in each
accumulation group, including the final incomplete group.

| Configuration | Test Accuracy | Validation Accuracy | Throughput |
|---|---:|---:|---:|
| Batch 64 | 90.34% | 90.83% | 3586.14 |
| Batch 256 | 89.25% | 89.52% | 3764.91 |
| Batch 64 x 4 | 89.21% | 89.70% | 3759.33 |

The absolute test accuracy difference between direct batch
256 and gradient accumulation was 0.04 percentage points.

![Training loss comparison](results/gradient_accumulation/train_loss.png)

![Validation accuracy comparison](results/gradient_accumulation/val_accuracy.png)

The results demonstrate that gradient accumulation
successfully approximated the behavior of a larger batch.

Exact numerical equivalence is not guaranteed because
of stochastic operations such as dropout and differences
in floating-point computation.

## 9. Task 7 – Checkpoint Recovery

Training was stopped in a controlled manner after epoch 3.

The model was subsequently restored from its saved checkpoint
and training continued from epoch 4 until epoch 5.

| Metric | Uninterrupted | Resumed |
|---|---:|---:|
| Test accuracy | 90.34% | 90.34% |
| Best validation accuracy | 90.83% | 90.83% |
| Test loss | 0.265528 | 0.265528 |
| Completed epochs | 5 | 5 |

Maximum recorded differences:

- Training loss: 0.0
- Training accuracy: 0.0
- Validation loss: 0.0
- Validation accuracy: 0.0

![Checkpoint loss comparison](results/checkpoint_recovery/train_loss.png)

![Checkpoint accuracy comparison](results/checkpoint_recovery/val_accuracy.png)

The uninterrupted and resumed training curves matched
exactly in this experiment.

This demonstrates successful recovery of the training state
under the tested deterministic configuration.

## 10. Task 8 – Individual Project Proposal

### AI-Based Cultural Heritage Recognition in Türkiye

**Application Name:** Miras AI

The project aims to recognize categories of Turkish
historical and cultural heritage from images using
a convolutional neural network (CNN).

The system is intended to introduce Turkish cultural
heritage through image classification and informative
descriptions.

Planned features:

- Cultural heritage image classification
- Image upload and prediction
- Prediction confidence
- Historical and cultural information
- Streamlit user interface
- INT8 model quantization

The dataset, success metrics and deployment targets
are specified in the approved project proposal.

[Individual Project Proposal](individual_project/proposal.pdf)

**Instructor approval: Approved.**

Model training and performance evaluation will be
completed as part of the individual project milestone.

## 11. Experimental Limitations

- Full epoch PyTorch profiling could not be completed
  because of excessive memory consumption.
- Full epoch phase timing was measured separately.
- Peak memory measurements are approximate.
- Most model experiments use one fixed random seed.
- Optimizer configurations use different initial learning rates.
- Performance measurements are hardware-dependent.
- Checkpoint recovery represents a controlled interruption,
  not an unexpected operating system failure.
- The individual project deployment targets are proposed
  requirements, not measured results.

## 12. Conclusion

The laboratory established a reproducible machine learning
training pipeline with systematic performance evaluation.

The results showed that:

- Backward propagation was the main training bottleneck.
- Zero DataLoader workers provided the best data loading
  throughput in the tested environment.
- Smaller batches achieved higher accuracy under the
  fixed training budget.
- Batch size 128 provided the highest training throughput.
- Adam with CosineAnnealingLR achieved the best validation
  accuracy among the optimizer and scheduler configurations.
- Gradient accumulation successfully approximated a
  larger batch size.
- Checkpoint recovery reproduced the uninterrupted
  training results exactly.

These experiments illustrate important trade-offs between
accuracy, computational efficiency, memory consumption,
and training reliability in machine learning systems.