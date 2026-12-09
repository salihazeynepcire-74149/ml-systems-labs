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
individual project, Miras AI - Cultural Heritage Recognition.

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

### AI-Based Cultural Heritage Recognition in Türkiye

**Application:** Miras AI

**Student:** Saliha Zeynep Cire (74149)

#### Dataset and Model

- Dataset: Türkiye Tarihi Yerler (TTY-20)
- Total images: 4,755
- Training images: 3,328
- Validation images: 721
- Test images: 706
- Classes: 20
- Architecture: MobileNetV3-Small
- Precision: FP32
- Epochs: 10
- Batch size: 32
- Optimizer: Adam
- Training device: Apple MPS
- Invalid images: 0
- Exact duplicate groups: 0

#### Baseline Results

| Metric | Result |
|---|---:|
| Test accuracy | 89.38% |
| Validation accuracy | 87.93% |
| Top-3 accuracy | 97.03% |
| Macro F1 | 0.8922 |
| Model size | 6.28 MB |
| Mean CPU latency | 51.55 ms |

The numerical accuracy and latency targets are met
on the revised dataset.

The optimized model size target of 5 MB remains
pending. INT8 quantization, ONNX export and
Streamlit integration are future work.

The original Roboflow dataset was replaced by TTY-20
due to acquisition difficulties. The revised task
recognizes 20 specific landmarks. Approval of this
scope change remains pending.

Near-duplicate leakage has not been independently
ruled out.

- [Project README](individual_project/README.md)
- [Data Card](individual_project/data_card.md)
- [Metrics](individual_project/metrics.json)
- [Original Proposal](individual_project/proposal.pdf)

![Accuracy](individual_project/results/training_accuracy.png)

![Confusion Matrix](individual_project/results/confusion_matrix.png)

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

See [Miras AI instructions](individual_project/README.md).

## Dataset Sources

- Fashion-MNIST:
  https://github.com/zalandoresearch/fashion-mnist

- Turkiye Tarihi Yerler (TTY-20):
  https://huggingface.co/datasets/KeremTT/turkiye-tarihi-yerler-tty20

- [Data Card](individual_project/data_card.md)
- [Proposal Amendment](individual_project/PROPOSAL_AMENDMENT.md)

## Limitations

- Quantization does not guarantee faster CPU inference.
- Latency measurements depend on runtime and hardware conditions.
- The 4-bit and 2-bit storage estimates assume theoretical
  bit packing rather than actual packed model deployment.
- Miras AI recognizes only 20 supported landmarks.
- Near-duplicate image leakage has not been independently ruled out.
- Real-world landmark recognition requires further testing.
- Individual project optimization remains future work.
- Approval of the revised dataset remains pending.

## Report

The complete experimental analysis, deployment recommendations,
and conclusions are available in [report.md](report.md).