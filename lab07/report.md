# Lab 07 – Model Compression and Knowledge Distillation

**Student:** Saliha Zeynep Cire  
**Student ID:** 74149  
**Course:** Machine Learning [CII5SE039CI]

## 1. Introduction

The objective of this laboratory is to investigate neural network compression through unstructured pruning, structured pruning, and knowledge distillation.

The experiments evaluate the trade-offs between classification accuracy, model size, computational complexity, inference latency, and estimated energy consumption.

## 2. Experimental Setup

| Configuration | Value |
|---|---|
| Dataset | Fashion-MNIST |
| Training samples | 60,000 |
| Test samples | 10,000 |
| Hardware | Apple M2 |
| Framework | PyTorch |
| Device | CPU |
| CPU threads | 4 |
| Random seed | 42 |
| Batch size | 64 |
| Optimizer | Adam |
| Initial learning rate | 0.001 |
| Fine-tuning learning rate | 0.0001 |

All models were evaluated using the same test dataset and CPU environment.

## 3. Task 1 – Baseline Teacher CNN

An oversized CNN containing 997,434 trainable parameters was developed and trained for 10 epochs.

The architecture consists of three convolutional layers, max-pooling layers, and two fully connected layers.

### Baseline Results

| Metric | Result |
|---|---:|
| Parameters | 997,434 |
| Training accuracy | 97.79% |
| Test accuracy | 92.30% |
| Final training loss | 0.0590 |
| Test loss | 0.3119 |
| Training duration | 277.44 s |
| Checkpoint size | 3.994 MB |

![Training Loss](results/baseline/loss_curve.png)

![Training Accuracy](results/baseline/accuracy_curve.png)

The difference between training and test accuracy indicates some degree of overfitting.

## 4. Task 2 – Unstructured Pruning

Global and layer-wise magnitude pruning were applied independently to the baseline model.

The following sparsity levels were evaluated: 0%, 25%, 50%, 75%, 90%, and 95%.

Each configuration was fine-tuned for three epochs while maintaining the pruning masks.

### Results

| Sparsity | Global Before | Global After | Layer-wise Before | Layer-wise After |
|---|---:|---:|---:|---:|
| 0% | 92.30% | 93.13% | 92.30% | 93.13% |
| 25% | 92.29% | 93.17% | 92.03% | 93.07% |
| 50% | 92.23% | 93.08% | 85.12% | 92.74% |
| 75% | 91.74% | 92.95% | 58.02% | 91.46% |
| 90% | 85.22% | 92.39% | 20.01% | 85.59% |
| 95% | 61.02% | 90.31% | 10.36% | 79.18% |

![Unstructured Pruning](results/unstructured_pruning/pruning_comparison.png)

### Discussion

Global pruning preserved accuracy better than layer-wise pruning, especially at high sparsity levels.

At 90% sparsity, global pruning achieved 92.39% test accuracy after fine-tuning, compared with 85.59% for layer-wise pruning.

The 0% pruning configurations achieved 93.13% accuracy after additional training. Therefore, improvements over the original baseline cannot be attributed exclusively to pruning.

Unstructured pruning does not physically reduce the dimensions of dense weight tensors.

## 5. Task 3 – Structured Pruning

Structured pruning was implemented by removing convolutional filters according to their L2 norms.

The dimensions of subsequent convolutional and fully connected layers were adjusted accordingly.

### Results

| Pruning Ratio | Remaining Channels | Parameters | Accuracy Before | Accuracy After |
|---|---|---:|---:|---:|
| 10% | 29, 58, 115 | 888,665 | 92.12% | 93.31% |
| 25% | 24, 48, 96 | 731,194 | 90.81% | 93.00% |
| 50% | 16, 32, 64 | 476,474 | 83.93% | 92.16% |

![Structured Accuracy](results/structured_pruning/accuracy_comparison.png)

![Parameter Reduction](results/structured_pruning/parameter_comparison.png)

The 50% structured pruning configuration reduced the parameter count by 52.23%.

Its test accuracy was only 0.14 percentage points below the original baseline.

Unlike unstructured pruning, structured pruning reduces physical tensor dimensions and can improve standard dense CPU execution.

### 5.1 Dense and Sparse Storage

Compressed Sparse Row (CSR) storage was evaluated using the actual tensor values, column indices, and row pointers.

Convolutional weight tensors were flattened into matrices for CSR representation.

| Model | Dense Storage (MB) | CSR Storage (MB) |
|---|---:|---:|
| Baseline | 3.990 | 11.969 |
| Global 25% | 3.990 | 8.978 |
| Global 50% | 3.990 | 5.987 |
| Global 75% | 3.990 | 2.996 |
| Global 90% | 3.990 | 1.201 |
| Global 95% | 3.990 | 0.603 |
| Structured 50% | 1.906 | 5.718 |

![Storage Comparison](results/storage_latency/storage_comparison.png)

CSR storage becomes beneficial at sufficiently high sparsity levels because sparse indices introduce additional storage overhead.

At 95% global sparsity, CSR tensor storage is approximately 84.9% smaller than the original dense tensor storage.

These values represent tensor storage requirements, not serialized checkpoint file sizes.

### 5.2 Inference Latency

Latency measurements used:

- CPU execution
- Four CPU threads
- Batch size of one
- 20 warm-up iterations
- 200 measured iterations
- Inference mode
- Identical input samples

| Model | Mean Latency (ms) |
|---|---:|
| Baseline | 0.291765 |
| Global 50% | 0.320366 |
| Global 90% | 0.323939 |
| Global 95% | 0.308490 |
| Structured 10% | 0.295276 |
| Structured 25% | 0.278615 |
| Structured 50% | 0.212546 |

![Latency Comparison](results/storage_latency/latency_comparison.png)

Structured 50% pruning achieved a measured speedup of approximately 1.37x.

Unstructured pruning did not provide a consistent latency improvement because the models were executed using standard dense operations.

## 6. Task 4 – Knowledge Distillation

A compact Student CNN containing 99,550 parameters was developed.

Two training configurations were evaluated:

1. Standard supervised learning with cross-entropy loss.
2. Knowledge distillation using the trained teacher model.

### Distillation Configuration

- Temperature: 4.0
- Alpha: 0.5
- Training epochs: 10
- Learning rate: 0.001
- Optimizer: Adam

The combined loss function was:

L = alpha × CE + (1 - alpha) × T² × KL(P_teacher || P_student)

The teacher model remained frozen during student training.

Both student models used the same architecture, initialization seed, and training data order.

### Results

| Metric | Teacher | Plain Student | Distilled Student |
|---|---:|---:|---:|
| Parameters | 997,434 | 99,550 | 99,550 |
| Test accuracy | 92.30% | 91.46% | 90.88% |
| Test loss | 0.3119 | 0.2481 | 0.3525 |
| Model size (MB) | 3.994 | 0.402 | 0.402 |
| Training time (s) | 277.44 | 114.41 | 200.78 |

![Student Accuracy](results/knowledge_distillation/test_accuracy_comparison.png)

![Training Accuracy](results/knowledge_distillation/training_accuracy.png)

### Discussion

Both student models reduced the parameter count by approximately 90.02%.

The plain student achieved higher accuracy than the distilled student by 0.58 percentage points.

Knowledge distillation did not improve accuracy under the selected configuration.

Possible explanations include the selected temperature, loss weighting, teacher calibration, and student capacity. Additional validation experiments would be required to investigate these possibilities.

Distillation increased training time because teacher inference was required during training.

## 7. Task 5 – Final Efficiency Comparison

All 18 model configurations were evaluated using accuracy, model size, parameter count, computational complexity, inference latency, and estimated energy consumption.

### Complete Comparison

| Model | Accuracy (%) | Parameters | MACs | Latency (ms) | Energy (mJ/inference) |
|---|---:|---:|---:|---:|---:|
| Baseline | 92.30 | 997434 | 8355744 | 0.260695 | 3.952 |
| Global 0% | 93.13 | 997434 | 8355744 | 0.247636 | 4.006 |
| Global 25% | 93.17 | 997434 | 8355744 | 0.266795 | 4.563 |
| Global 50% | 93.08 | 997434 | 8355744 | 0.283939 | 5.585 |
| Global 75% | 92.95 | 997434 | 8355744 | 0.284519 | 4.280 |
| Global 90% | 92.39 | 997434 | 8355744 | 0.448451 | 4.403 |
| Global 95% | 90.31 | 997434 | 8355744 | 0.286031 | 4.200 |
| Layer-wise 0% | 93.13 | 997434 | 8355744 | 0.313770 | 4.056 |
| Layer-wise 25% | 93.07 | 997434 | 8355744 | 0.274708 | 3.996 |
| Layer-wise 50% | 92.74 | 997434 | 8355744 | 0.275198 | 3.981 |
| Layer-wise 75% | 91.46 | 997434 | 8355744 | 0.272089 | 4.113 |
| Layer-wise 90% | 85.59 | 997434 | 8355744 | 0.288081 | 3.973 |
| Layer-wise 95% | 79.18 | 997434 | 8355744 | 0.433191 | 3.927 |
| Structured 10% | 93.31 | 888665 | 6926022 | 0.272574 | 3.857 |
| Structured 25% | 93.00 | 731194 | 4912416 | 0.260591 | 3.476 |
| Structured 50% | 92.16 | 476474 | 2372256 | 0.191386 | 2.883 |
| Student Plain | 91.46 | 99550 | 1110744 | 0.148388 | 2.165 |
| Student Distilled | 90.88 | 99550 | 1110744 | 0.292504 | 2.526 |

The latency values in this table were obtained during a separate final benchmarking run.

### 7.1 Data Efficiency

All training configurations used the same Fashion-MNIST training dataset.

Knowledge distillation provided additional supervision through teacher predictions without requiring additional labeled training samples.

No reduction in the number of training samples was experimentally evaluated.

### 7.2 Model Efficiency

The plain student achieved approximately 9.94x checkpoint compression compared with the teacher.

Structured pruning reduced model dimensions, while unstructured pruning primarily introduced weight sparsity.

![Model Size](results/efficiency_comparison/model_size.png)

### 7.3 Computational Efficiency

The baseline required 8,355,744 dense MACs per inference.

Structured 50% pruning reduced this value to 2,372,256 MACs, representing approximately 71.61% computational reduction.

The student models required 1,110,744 MACs, representing approximately 86.71% reduction.

Estimated FLOPs were calculated as twice the dense MAC count. Other operations, such as activation and pooling operations, were excluded.

![Compute Comparison](results/efficiency_comparison/compute.png)

### 7.4 Energy Efficiency

Energy consumption was estimated using CodeCarbon in offline mode with Poland as the country configuration.

Each model performed 20,000 inference iterations.

The plain student had the lowest estimated energy consumption per inference.

Compared with the baseline, the plain student reduced estimated energy consumption by approximately 45.22%.

![Energy Comparison](results/efficiency_comparison/energy.png)

These values are machine-level estimates and should not be interpreted as direct electrical measurements of individual model operations.

### 7.5 Accuracy and Latency Trade-off

![Accuracy Latency Trade-off](results/efficiency_comparison/accuracy_latency_tradeoff.png)

Structured 10% pruning achieved the highest observed test accuracy.

Structured 50% pruning provided a strong balance between accuracy, model size, and computational requirements.

The plain student provided the smallest practical model and the fastest observed inference.

The two student models have identical architectural complexity. Their measured latency difference may result from system load and benchmarking variability rather than knowledge distillation itself.

## 8. Deployment Recommendations

| Platform | Suggested Model | Reason |
|---|---|---|
| Cloud | Structured 10% | Highest observed accuracy |
| Edge | Structured 50% | Balanced accuracy and efficiency |
| Mobile | Student Plain | Small model and low latency |
| TinyML | Student architecture with further optimization | Reduced parameters and compute |

Actual deployment feasibility depends on target hardware, runtime support, available memory, and energy constraints.

TinyML deployment would require further optimization and device-specific testing.

## 9. Limitations

- Experiments were conducted using one random seed.
- Only one CPU environment was evaluated.
- Sparse inference acceleration was not directly benchmarked.
- Energy measurements were estimated using CodeCarbon.
- Benchmarking results are affected by background processes and thermal conditions.
- No independent validation set was used for model selection.
- Pruned models received additional fine-tuning.
- Distillation hyperparameters were not extensively optimized.
- No experiments were conducted on physical mobile or microcontroller devices.

## 10. Conclusion

This laboratory demonstrates that model compression involves trade-offs between accuracy, storage requirements, computational cost, and energy efficiency.

Global pruning preserved accuracy better than layer-wise pruning at high sparsity levels. However, zero-valued weights did not consistently improve dense CPU inference latency.

Structured pruning reduced physical model dimensions and computational requirements while maintaining competitive accuracy.

The plain Student CNN achieved approximately 9.94x checkpoint compression, 1.76x measured speedup, and substantially lower estimated inference energy.

Knowledge distillation did not outperform standard student training under the selected configuration.

Overall, structured pruning and compact model architectures demonstrated practical benefits for resource-constrained machine learning deployment.

## 11. References

1. Reddi, V. J. Introduction to Machine Learning Systems: Principles and Practices of Engineering Artificially Intelligent Systems.
2. Machine Learning Laboratory Manual, Lab 07.
3. Hinton, G., Vinyals, O., and Dean, J. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531.
4. Han, S., Mao, H., and Dally, W. J. (2016). Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding.
5. Xiao, H., Rasul, K., and Vollgraf, R. (2017). Fashion-MNIST: A Novel Image Dataset for Benchmarking Machine Learning Algorithms. arXiv:1708.07747.
6. PyTorch Documentation: https://pytorch.org/docs/
7. CodeCarbon Documentation: https://codecarbon.io/

## 12. Reproducibility

The source code, training histories, model checkpoints, comparison tables, energy estimates, and generated visualizations are included in the laboratory directory.

The complete numerical results are available in:

[Final Comparison CSV](results/efficiency_comparison/final_comparison.csv)