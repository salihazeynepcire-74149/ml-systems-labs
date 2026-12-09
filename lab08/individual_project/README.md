# Miras AI

## AI-Based Cultural Heritage Recognition in Türkiye

### Student Information

- Student: Saliha Zeynep Cire
- Student ID: 74149
- University: Vistula University
- Course: Machine Learning [CII5SE039CI]

## Project Overview

Miras AI is an image classification project designed
to recognize 20 historical, cultural and natural
landmarks in Türkiye using deep learning.

The project aims to promote Turkish cultural heritage
through artificial intelligence.

## Dataset

Türkiye Tarihi Yerler (TTY-20)

- Total images: 4,755
- Training images: 3,328
- Validation images: 721
- Test images: 706
- Number of classes: 20

[Dataset Source](https://huggingface.co/datasets/KeremTT/turkiye-tarihi-yerler-tty20)

[Data Card](data_card.md)

## Model Architecture

- MobileNetV3-Small
- ImageNet pretrained weights
- PyTorch framework
- Input size: 224 x 224 RGB
- Output classes: 20
- Parameters: 1,538,356
- Precision: FP32

## Training Configuration

| Parameter | Value |
|---|---|
| Epochs | 10 |
| Batch size | 32 |
| Optimizer | Adam |
| Backbone learning rate | 0.0001 |
| Classifier learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Random seed | 42 |
| Training device | Apple MPS |
| Best epoch | 9 |
| Training duration | 669.09 seconds |

## Baseline Results

| Metric | Result |
|---|---:|
| Validation accuracy | 87.93% |
| Test accuracy | 89.38% |
| Top-3 test accuracy | 97.03% |
| Macro F1-score | 0.8922 |
| Test loss | 0.4032 |
| Model size | 6.28 MB |
| Mean CPU latency | 51.55 ms |
| P50 latency | 51.49 ms |
| P95 latency | 52.19 ms |
| P99 latency | 54.15 ms |

Latency was measured using CPU inference with
four threads, batch size one, 30 warm-up iterations
and 200 measured repetitions.

Image preprocessing is excluded from inference latency.

## Training Results

### Accuracy

![Accuracy](results/training_accuracy.png)

### Loss

![Loss](results/training_loss.png)

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

### Latency Distribution

![Latency](results/latency_distribution.png)

## Installation

Python 3.11 is recommended.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Project

```bash
python download_dataset.py
python validate_dataset.py
python data_pipeline.py
python model.py
python train_baseline.py
python evaluate_baseline.py
```

To evaluate the existing trained checkpoint without
retraining, download the dataset and run:

```bash
python evaluate_baseline.py
```

## Project Structure

- proposal.pdf - Original project proposal
- data_card.md - Dataset documentation
- download_dataset.py - Dataset acquisition
- validate_dataset.py - Data validation
- data_pipeline.py - Data preprocessing
- model.py - CNN architecture
- train_baseline.py - Model training
- evaluate_baseline.py - Model evaluation
- metrics.json - Baseline evaluation metrics
- checkpoints/ - Trained model
- results/ - Experimental results
- requirements.txt - Python dependencies

## Current Progress

The baseline milestone has been implemented:

- Dataset acquisition and validation
- Data preprocessing
- CNN architecture
- Baseline training
- Test evaluation
- CPU inference benchmarking
- Experimental documentation

## Dataset Revision

TTY-20 replaces the initially considered dataset
because of acquisition difficulties.

The implementation recognizes specific landmarks
rather than broad cultural heritage categories.

Approval of this dataset change remains to be confirmed.

## Limitations

The model is limited to 20 known classes.
Near-duplicate images have not been independently
excluded from all dataset splits.

The current model is an unoptimized FP32 baseline.
Latency and accuracy may vary across environments.

## Future Work

- INT8 quantization
- Optimized inference
- Streamlit interface
- Historical and cultural descriptions
- Final deployment evaluation

These features are planned but not yet implemented.

