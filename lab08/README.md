# Lab 08 – Quantization and Model Export

## Student Information

- Student: Saliha Zeynep Cire
- Student ID: 74149
- Course: Machine Learning [CII5SE039CI]
- Group: 01
- University: Vistula University

## Overview

This laboratory investigates model quantization, compression,
ONNX export, inference performance, and deployment trade-offs.

The experiments use the Fashion-MNIST models developed in Lab 07.
The laboratory also includes the baseline implementation of the
individual project, AI-Based Personal Finance Assistant.

## Environment

- Python 3.11.8
- PyTorch 2.15.0
- ONNX 1.23.2
- ONNX Runtime 1.32.0
- Apple Silicon CPU
- Quantization backend: QNNPACK
- Random seed: 42

## Laboratory Tasks

### Task 1 – Manual Quantization

Manual symmetric quantization was applied to a selected weight
tensor using 8-bit, 4-bit, and 2-bit precision.

Both per-tensor and per-channel quantization were evaluated
using reconstruction errors and theoretical storage requirements.

Per-channel quantization produced lower reconstruction errors
at all three precision levels.

Results: [Manual Quantization](results/manual_quantization/)

### Task 2 – Dynamic Post-Training Quantization

Dynamic INT8 quantization was applied to the linear layers
of the teacher CNN.

- FP32 accuracy: 92.30%
- Dynamic INT8 accuracy: 92.32%
- FP32 model size: 3.994 MB
- Dynamic INT8 model size: 1.282 MB
- Compression ratio: 3.12x

Results: [Dynamic Quantization](results/dynamic_quantization/)

### Task 3 – Static Post-Training Quantization

Static INT8 quantization was performed using layer fusion
and 500 randomly selected training images for calibration.

- Test accuracy: 92.31%
- Model size: 1.007 MB
- Compression ratio: 3.97x

Static quantization reduced model storage considerably,
but did not consistently improve inference latency.

Results: [Static Quantization](results/static_quantization/)

### Task 4 – ONNX Export and Validation

The FP32 teacher CNN was exported to ONNX using opset 17.

Numerical validation was performed on 10,000 test images.

- PyTorch accuracy: 92.30%
- ONNX accuracy: 92.30%
- Prediction agreement: 100%
- Maximum absolute difference: 0.00006294
- Required tolerance: 0.0001
- Validation status: PASSED

Results: [ONNX Export](results/onnx_export/)

ONNX model:
[teacher_baseline.onnx](checkpoints/onnx/teacher_baseline.onnx)

### Task 5 – Combined Optimization

Structured pruning, knowledge distillation, compact model
architectures, and INT8 quantization were compared.

| Model | Accuracy | Size (MB) | Mean Latency (ms) |
|---|---:|---:|---:|
| Baseline FP32 | 92.30% | 3.994 | 0.7731 |
| Pruned FP32 | 92.16% | 1.910 | 0.5188 |
| Student FP32 | 91.46% | 0.402 | 0.3965 |
| Distilled FP32 | 90.88% | 0.402 | 0.2514 |
| Baseline Dynamic INT8 | 92.32% | 1.282 | 0.9150 |
| Baseline Static INT8 | 92.31% | 1.007 | 0.7056 |
| Pruned Dynamic INT8 | 92.16% | 0.553 | 0.5397 |
| Pruned Static INT8 | 92.17% | 0.486 | 0.5611 |
| Distilled Dynamic INT8 | 90.78% | 0.120 | 0.2936 |
| Student Dynamic INT8 | 91.47% | 0.119 | 0.4855 |

The highest compression ratio was 33.43x, achieved by the
dynamic INT8 student model.

The pruned static INT8 model provides a strong balance
between classification accuracy and model size.

Results: [Combined Optimization](results/combined_optimization/)

### Task 6 – Individual Project Baseline

**Project: AI-Based Personal Finance Assistant**

The objective is to develop a lightweight MLP classifier
for automatic financial transaction categorization.

Two baseline experiments were conducted.

#### Experiment V1

Dataset: Personal Finance Data

- Original transactions: 1,500
- Expense records: 1,222
- Input features: 1,003
- Classes: 8
- Test accuracy: 13.59%
- Model size: 0.553 MB
- Mean model latency: 0.0435 ms

The initial dataset produced severe overfitting and poor
generalization. The original experiment is retained for
transparency and reproducibility.

#### Experiment V2

Dataset: US Bank Transaction Categories v2

- Original transactions: 68,000
- Cleaned debit transactions: 36,119
- Training samples: 25,283
- Validation samples: 5,418
- Test samples: 5,418
- Input features: 4,000
- Transaction categories: 16
- Model parameters: 521,424

Architecture:

4000 -> 128 -> 64 -> 16

The model uses character-level TF-IDF features, ReLU
activation, dropout, and the Adam optimizer.

#### V2 Baseline Results

| Metric | Target | Result |
|---|---:|---:|
| Test accuracy | >= 90% | 97.90% |
| Mean inference latency | <= 50 ms | 0.0880 ms |
| Model size | <= 5 MB | 2.089 MB |
| Macro F1-score | N/A | 0.9804 |

All three numerical targets were achieved on the synthetic
test dataset using model-only inference latency.

Real-world transaction classification, end-to-end application
latency, INT8 optimization of the finance model, and the
Streamlit application remain future project work.

- [Project Proposal](individual_project/proposal.pdf)
- [Data Card](individual_project/data_card.md)
- [V1 Results](individual_project/results/)
- [V2 Results](individual_project/v2/results/)
- [V2 Metrics](individual_project/v2/results/metrics.json)
- [V2 Baseline Model](individual_project/v2/checkpoints/finance_baseline.pt)

## Installation

Create and activate a Python virtual environment:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Laboratory

Run the following commands from the lab08 directory:

```bash
python manual_quantization.py
python dynamic_quantization.py
python static_quantization.py
python onnx_export.py
python combined_optimization.py
```

The Fashion-MNIST dataset can be downloaded by the dataset
loader. The required FP32 checkpoints originate from Lab 07.

## Running the Individual Project

Download the original CSV files from the dataset sources
and place them in individual_project/data/.

Required filenames:

- Personal_Finance_Dataset.csv
- transactions-synthetic.csv

To reproduce the first experiment:

```bash
python individual_project/preprocessing.py
python individual_project/train_baseline.py
```

To reproduce the second experiment:

```bash
python individual_project/v2/preprocessing.py
python individual_project/v2/train_baseline.py
```

## Dataset Sources

- Fashion-MNIST:
  https://github.com/zalandoresearch/fashion-mnist

- Personal Finance Data:
  https://www.kaggle.com/datasets/ramyapintchy/personal-finance-data

- US Bank Transaction Categories v2:
  https://huggingface.co/datasets/DoDataThings/us-bank-transaction-categories-v2

Both financial datasets are synthetic and are listed under
the MIT license on their respective dataset pages.

## Limitations

- Quantization does not guarantee faster CPU inference.
- Latency measurements depend on runtime and hardware conditions.
- The 4-bit and 2-bit storage estimates assume theoretical
  bit packing rather than actual packed model deployment.
- The finance datasets contain synthetic transactions.
- The V2 dataset does not contain transaction amounts or dates.
- Similar merchant names and transaction templates may occur
  across different dataset splits.
- The V1 and V2 results use different datasets and label spaces
  and are not a controlled comparison of model architectures.
- Real-world financial classification performance has not
  yet been established.

## Report

The complete experimental analysis, deployment recommendations,
and conclusions are available in [report.md](report.md).