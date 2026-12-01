# Lab 07 – Model Compression: Pruning and Knowledge Distillation

## Student Information

- Student: Saliha Zeynep Cire
- Student ID: 74149
- Course: Machine Learning [CII5SE039CI]
- Dataset: Fashion-MNIST

## Overview

This laboratory investigates model compression techniques and their effects on classification accuracy, model size, computational cost, inference latency, and estimated energy consumption.

The experiments compare an oversized Teacher CNN, unstructured pruning, structured pruning, a compact Student CNN, and knowledge distillation.

## Experimental Environment

- Hardware: Apple M2
- Platform: macOS
- Python: 3.11
- Framework: PyTorch
- Device: CPU
- CPU threads: 4
- Random seed: 42
- Training samples: 60,000
- Test samples: 10,000
- Batch size: 64

## Laboratory Tasks

### Task 1 – Baseline Model

An oversized Teacher CNN containing 997,434 parameters was trained for 10 epochs using the Adam optimizer.

The baseline achieved 92.30% test accuracy.

### Task 2 – Unstructured Pruning

Global and layer-wise magnitude pruning were applied at the following sparsity levels:

- 0%
- 25%
- 50%
- 75%
- 90%
- 95%

Each configuration received three fine-tuning epochs while maintaining the pruning masks.

### Task 3 – Structured Pruning

Convolutional filters were removed using L2-norm importance scores.

The investigated pruning ratios were 10%, 25%, and 50%.

Structured pruning physically reduced model dimensions and computational requirements.

Dense, CSR, and hybrid storage requirements were also compared.

### Task 4 – Knowledge Distillation

A compact Student CNN containing 99,550 parameters was trained with and without knowledge distillation.

Distillation settings:

- Temperature: 4.0
- Alpha: 0.5
- Epochs: 10

Both students used the same architecture, initialization seed, and training configuration.

### Task 5 – Efficiency Comparison

All 18 model configurations were compared using:

- Test accuracy
- Parameter count
- Checkpoint size
- Dense and sparse storage requirements
- Inference latency
- MACs and estimated FLOPs
- Estimated energy consumption
- Speedup
- Compression ratio

## Main Results

| Model | Accuracy | Parameters | Size (MB) | Latency (ms) |
|---|---:|---:|---:|---:|
| Baseline | 92.30% | 997434 | 3.994 | 0.2607 |
| Global 25% | 93.17% | 997434 | 3.994 | 0.2668 |
| Global 90% | 92.39% | 997434 | 3.994 | 0.4485 |
| Structured 10% | 93.31% | 888665 | 3.559 | 0.2726 |
| Structured 25% | 93.00% | 731194 | 2.929 | 0.2606 |
| Structured 50% | 92.16% | 476474 | 1.910 | 0.1914 |
| Student Plain | 91.46% | 99550 | 0.402 | 0.1484 |
| Student Distilled | 90.88% | 99550 | 0.402 | 0.2925 |

## Project Structure

```text
lab07/
├── models.py
├── dataset.py
├── train_baseline.py
├── unstructured_pruning.py
├── structured_pruning.py
├── storage_latency.py
├── knowledge_distillation.py
├── efficiency_comparison.py
├── checkpoints/
├── results/
│   ├── baseline/
│   ├── unstructured_pruning/
│   ├── structured_pruning/
│   ├── storage_latency/
│   ├── knowledge_distillation/
│   └── efficiency_comparison/
├── requirements.txt
├── README.md
├── report.md
└── .gitignore
```

## Installation

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Experiments

Execute the following scripts in order:

```bash
python models.py
python dataset.py
python -u train_baseline.py
python -u unstructured_pruning.py
python -u structured_pruning.py
python -u storage_latency.py
python -u knowledge_distillation.py
python -u efficiency_comparison.py
```

Fashion-MNIST is downloaded automatically.

## Results and Visualizations

- [Baseline training loss](results/baseline/loss_curve.png)
- [Unstructured pruning comparison](results/unstructured_pruning/pruning_comparison.png)
- [Structured pruning accuracy](results/structured_pruning/accuracy_comparison.png)
- [Storage comparison](results/storage_latency/storage_comparison.png)
- [Knowledge distillation comparison](results/knowledge_distillation/test_accuracy_comparison.png)
- [Accuracy and latency trade-off](results/efficiency_comparison/accuracy_latency_tradeoff.png)
- [Energy comparison](results/efficiency_comparison/energy.png)
- [Complete numerical results](results/efficiency_comparison/final_comparison.csv)

## Key Findings

- Global pruning preserved accuracy better than layer-wise pruning at high sparsity levels.
- Unstructured pruning did not consistently accelerate standard dense CPU inference.
- Structured pruning reduced physical model size and computational requirements.
- The plain Student CNN achieved approximately 9.94x checkpoint compression and 1.76x measured inference speedup.
- Knowledge distillation did not improve student accuracy under the selected experimental configuration.
- Energy consumption was estimated using CodeCarbon rather than measured with an external power meter.

## Limitations

The experiments use a single random seed and CPU environment. Timing and energy estimates are subject to system load and measurement variability.

Pruned models receive additional fine-tuning. The 0% pruning configurations provide controls for this additional training.

The test set is used for comparative evaluation, and no independent validation set is used for model selection.

## Conclusion

Structured pruning and compact neural network architectures provide practical benefits for resource-constrained deployment. Unstructured pruning requires suitable sparse storage formats and hardware-aware execution to achieve its full efficiency potential.