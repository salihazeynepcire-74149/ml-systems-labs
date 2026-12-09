# Lab 06 – Training Pipelines and Performance Optimization

## Student Information

- Student: Saliha Zeynep Cire
- Student ID: 74149
- Course: Machine Learning [CII5SE039CI]
- University: Vistula University

## Overview

This laboratory focuses on reproducible machine learning training pipelines, performance profiling, hyperparameter optimization, gradient accumulation, and checkpoint recovery.

## Model and Dataset

- Model: SalihaCNN
- Dataset: Fashion-MNIST
- Model parameters: 313,130
- Training samples: 54,000
- Validation samples: 6,000
- Test samples: 10,000
- Random seed: 42
- Device: CPU
- CPU threads: 4

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Running the Experiments

```bash
python train.py --config configs/baseline.yaml
python profile_training.py
python profile_full_epoch.py
python benchmark_dataloader.py
python batch_size_study.py
python optimizer_scheduler_study.py
python gradient_accumulation_study.py
python checkpoint_recovery.py
```

## Main Results

| Experiment | Result |
|---|---|
| Baseline test accuracy | 90.34% |
| Best DataLoader worker count | 0 |
| Best batch size for accuracy | 32 |
| Highest batch study test accuracy | 91.34% |
| Best batch size for throughput | 128 |
| Best optimizer and scheduler by validation accuracy | Adam + CosineAnnealingLR |
| Best validation accuracy | 92.43% |
| Gradient accumulation accuracy difference | 0.04 percentage points |
| Checkpoint recovery accuracy difference | 0.00 percentage points |

## Experiment Tracking

MLflow is used to track experiment parameters, training metrics, and artifacts.

To open the MLflow dashboard:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Project Structure

- `configs/` - YAML experiment configurations
- `results/` - Experimental results and visualization plots
- `checkpoints/` - Model weights and training checkpoints
- `individual_project/` - Individual project proposal
- `model.py` - CNN architecture
- `dataset.py` - Dataset preparation
- `train.py` - Reproducible training pipeline
- `profile_training.py` - PyTorch operator profiling
- `profile_full_epoch.py` - Full epoch phase timing
- `benchmark_dataloader.py` - DataLoader performance benchmark
- `batch_size_study.py` - Batch size comparison
- `optimizer_scheduler_study.py` - Optimizer and scheduler comparison
- `gradient_accumulation_study.py` - Gradient accumulation experiment
- `checkpoint_recovery.py` - Checkpoint recovery experiment
- `requirements.txt` - Python dependencies
- `report.md` - Detailed experimental analysis

## Individual Project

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

## Experimental Limitations

Detailed PyTorch profiling was performed on 20 batches. Full epoch phase timing was measured separately using `time.perf_counter()` because continuous profiling caused excessive memory consumption.

Peak memory measurements in the batch size study are approximate process RSS measurements.

The optimizer comparison uses different initial learning rates for SGD and Adam.

Checkpoint recovery was evaluated using a controlled interruption after epoch 3.

## Conclusion

The experiments demonstrate the importance of reproducible training configurations, efficient data loading, batch size selection, learning rate scheduling, gradient accumulation, and reliable checkpoint recovery in machine learning systems.