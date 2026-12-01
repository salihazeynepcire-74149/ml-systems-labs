# Laboratory 08 Report
## Quantization and Model Export

**Student:** Saliha Zeynep Cire  
**Student ID:** 74149  
**Course:** Machine Learning [CII5SE039CI]  
**Group:** 01  
**University:** Vistula University  

---

## 1. Introduction

The objective of this laboratory is to investigate model
quantization, compression, inference performance, and
deployment strategies.

The experiments extend the Fashion-MNIST convolutional
neural networks developed in Laboratory 07.

The main objectives are:

- Implement manual quantization at different precision levels.
- Apply dynamic post-training quantization.
- Apply static post-training quantization.
- Export and validate a model using ONNX.
- Combine pruning, distillation, and quantization.
- Evaluate deployment trade-offs.
- Develop an individual project baseline.

## 2. Experimental Environment

| Component | Configuration |
|---|---|
| Hardware | Apple Silicon M2 |
| Device | CPU |
| Python | 3.11.8 |
| PyTorch | 2.15.0 |
| Torchvision | 0.29.2 |
| ONNX | 1.23.2 |
| ONNX Runtime | 1.32.0 |
| Quantization backend | QNNPACK |
| Random seed | 42 |
| Dataset | Fashion-MNIST |
| Training samples | 60,000 |
| Test samples | 10,000 |

The quantization experiments use four CPU threads.
The ONNX runtime comparison uses one CPU thread for
both runtimes.

Inference latency is measured using batch size 1,
20 warm-up iterations, and 200 measured iterations
for the Fashion-MNIST experiments.

The baseline teacher CNN contains 997,434 parameters.
The compact student CNN contains 99,550 parameters.

## 3. Task 1 – Manual Quantization

### 3.1 Methodology

The weight tensor from the first fully connected layer
of the teacher CNN was selected for quantization.

- Layer: classifier.1.weight
- Shape: 144 x 6272
- Number of weights: 903,168
- Original storage: 3,612,672 bytes
- Minimum value: -0.509615
- Maximum value: 0.518817

Symmetric quantization was implemented at 8-bit,
4-bit, and 2-bit precision.

The quantization scale is calculated as:

s = max(abs(w)) / (2^(b-1) - 1)

The quantized value is calculated as:

q = clip(round(w / s), -qmax, qmax)

The reconstructed value is:

w_hat = s * q

The zero point is zero.

Per-tensor quantization uses a single scale for
the entire weight tensor.

Per-channel quantization calculates a separate
scale for each output channel.

### 3.2 Results

| Precision | Method | MSE | MAE | Estimated Compression |
|---|---|---:|---:|---:|
| 8-bit | Per-tensor | 0.0000013951 | 0.0010222041 | 4.00x |
| 8-bit | Per-channel | 0.0000005019 | 0.0005018947 | 4.00x |
| 4-bit | Per-tensor | 0.0003162910 | 0.0143785011 | 8.00x |
| 4-bit | Per-channel | 0.0001587873 | 0.0088759130 | 7.99x |
| 2-bit | Per-tensor | 0.0042775990 | 0.0423716865 | 16.00x |
| 2-bit | Per-channel | 0.0038524261 | 0.0404132158 | 15.96x |

### 3.3 Storage Analysis

| Precision | Per-tensor Bytes | Per-channel Bytes |
|---|---:|---:|
| FP32 | 3,612,672 | 3,612,672 |
| 8-bit | 903,172 | 903,744 |
| 4-bit | 451,588 | 452,160 |
| 2-bit | 225,796 | 226,368 |

The estimated quantized storage includes the scale
values.

The 4-bit and 2-bit values represent theoretical
bit-packed storage. The experimental quantized tensors
are stored using INT8 containers rather than actual
4-bit or 2-bit packed representations.

The signed symmetric 2-bit configuration uses three
quantization levels: -1, 0, and 1.

### 3.4 Discussion

Reconstruction error increases as precision decreases.

Per-channel quantization provides lower reconstruction
error at every evaluated precision level because each
channel receives its own scaling factor.

INT8 provides the smallest reconstruction error among
the tested quantized representations.

The manual quantization results describe weight
reconstruction quality rather than the classification
accuracy of a fully quantized network.

Results:

![MSE comparison](results/manual_quantization/mse_comparison.png)

## 4. Task 2 – Dynamic Post-Training Quantization

### 4.1 Methodology

Dynamic quantization was applied to the linear layers
of the baseline teacher CNN using the QNNPACK backend.

The convolutional layers remain in FP32 precision.

No additional model training or calibration dataset
is required for this dynamic quantization experiment.

### 4.2 Results

| Metric | FP32 | Dynamic INT8 |
|---|---:|---:|
| Test accuracy | 92.30% | 92.32% |
| Test loss | 0.311932 | 0.312096 |
| Model size (MB) | 3.994261 | 1.281917 |
| Mean latency (ms) | 0.874929 | 0.449685 |
| Median latency (ms) | 0.367105 | 0.425875 |
| P95 latency (ms) | 1.812804 | 0.545256 |
| Compression ratio | 1.00x | 3.12x |
| Mean speedup | 1.00x | 1.95x |

### 4.3 Discussion

Dynamic quantization significantly reduces model
storage while preserving classification accuracy.

The measured mean latency improved in this experiment.
However, median latency increased.

This difference indicates that the mean result may
be affected by timing variability or unusually slow
baseline measurements.

Dynamic quantization therefore provides a clear
storage benefit, but a consistent latency improvement
cannot be established from this experiment alone.

The small accuracy increase of 0.02 percentage points
does not establish a general accuracy improvement.

![Dynamic accuracy](results/dynamic_quantization/accuracy_comparison.png)

![Dynamic model size](results/dynamic_quantization/size_comparison.png)

![Dynamic latency](results/dynamic_quantization/latency_comparison.png)

## 5. Task 3 – Static Post-Training Quantization

### 5.1 Methodology

Static quantization was implemented using:

- QuantStub and DeQuantStub.
- Convolution and ReLU fusion.
- Linear and ReLU fusion.
- QNNPACK quantization configuration.
- Representative calibration data.
- INT8 model conversion.

A total of 500 training images were randomly selected
using seed 42 for calibration.

The calibration procedure estimates activation ranges
before the model is converted into quantized operators.

The test dataset was not used for calibration.

### 5.2 Results

| Metric | FP32 | Static INT8 |
|---|---:|---:|
| Test accuracy | 92.30% | 92.31% |
| Test loss | 0.311932 | 0.311323 |
| Model size (MB) | 3.994261 | 1.006833 |
| Mean latency (ms) | 1.021110 | 1.384624 |
| Median latency (ms) | 0.882896 | 1.056084 |
| P95 latency (ms) | 1.706499 | 2.911114 |
| Compression ratio | 1.00x | 3.97x |
| Mean speedup | 1.00x | 0.74x |

### 5.3 Discussion

Static INT8 quantization reduces checkpoint storage
by approximately 75% while maintaining accuracy.

However, the quantized model is slower than the
FP32 model in this isolated experiment.

Quantization and dequantization overhead, operator
implementations, hardware support, and runtime
conditions may influence the observed latency.

A reduction in model size does not automatically
guarantee faster inference.

The QNNPACK backend was used because it was the
available quantization engine in the experimental
Apple Silicon environment.

![Static accuracy](results/static_quantization/accuracy_comparison.png)

![Static model size](results/static_quantization/size_comparison.png)

![Static latency](results/static_quantization/latency_comparison.png)

## 6. Task 4 – ONNX Export and Validation

### 6.1 Methodology

The baseline teacher CNN was exported to ONNX
using opset version 17.

The model accepts a dynamic batch dimension and
produces classification logits.

The exported model was checked using the ONNX
model checker and evaluated with ONNX Runtime
using CPUExecutionProvider.

Numerical validation was performed on the complete
Fashion-MNIST test dataset.

The required absolute numerical tolerance was 1e-4.

### 6.2 Numerical Validation

| Metric | Result |
|---|---:|
| Test images | 10,000 |
| PyTorch accuracy | 92.30% |
| ONNX accuracy | 92.30% |
| Prediction agreement | 100% |
| Maximum absolute difference | 0.0000629425 |
| Mean absolute difference | 0.0000065974 |
| Required tolerance | 0.0001 |
| Validation status | PASSED |

The maximum difference between the PyTorch and
ONNX output logits is below the required tolerance.

All predicted class labels match.

### 6.3 Runtime Comparison

| Metric | PyTorch | ONNX Runtime |
|---|---:|---:|
| Accuracy | 92.30% | 92.30% |
| Model size (MB) | 3.994261 | 3.992263 |
| Mean latency (ms) | 0.523390 | 0.504180 |
| Median latency (ms) | 0.491000 | 0.501834 |
| P95 latency (ms) | 0.618612 | 0.521471 |
| P99 latency (ms) | 0.827805 | 0.543927 |
| Mean speedup | 1.00x | 1.04x |

### 6.4 Discussion

ONNX export successfully preserves model predictions
within the required numerical tolerance.

ONNX Runtime achieves slightly lower mean, P95,
and P99 latency in this benchmark.

However, its median latency is slightly higher.

The measured mean speedup is small, and repeated
benchmarks would be required to establish a reliable
performance advantage.

ONNX provides a portable representation that may
support deployment across different inference runtimes.

![ONNX latency](results/onnx_export/latency_comparison.png)

## 7. Task 5 – Combined Optimization

### 7.1 Methodology

The following optimization methods were combined:

- Structured pruning.
- Knowledge distillation.
- Compact student architecture.
- Dynamic INT8 quantization.
- Static INT8 quantization.

The structured pruned teacher uses the channel
configuration 16, 32, and 64.

Dynamic quantization was applied to both teacher
and student models.

Static quantization was applied to the original
teacher and structured pruned teacher.

All ten configurations were evaluated again using
the same test dataset and CPU thread configuration.

### 7.2 Accuracy, Size and Latency Comparison

| Model | Accuracy (%) | Size (MB) | Mean (ms) | Median (ms) |
|---|---:|---:|---:|---:|
| Baseline FP32 | 92.30 | 3.994261 | 0.773097 | 0.684146 |
| Pruned FP32 | 92.16 | 1.910373 | 0.518762 | 0.452625 |
| Student FP32 | 91.46 | 0.402017 | 0.396546 | 0.348855 |
| Distilled FP32 | 90.88 | 0.402073 | 0.251398 | 0.228354 |
| Baseline Dynamic INT8 | 92.32 | 1.281937 | 0.915039 | 0.896667 |
| Baseline Static INT8 | 92.31 | 1.006861 | 0.705581 | 0.697500 |
| Pruned Dynamic INT8 | 92.16 | 0.552745 | 0.539682 | 0.540104 |
| Pruned Static INT8 | 92.17 | 0.485525 | 0.561140 | 0.558875 |
| Distilled Dynamic INT8 | 90.78 | 0.119565 | 0.293555 | 0.290583 |
| Student Dynamic INT8 | 91.47 | 0.119465 | 0.485482 | 0.476729 |

### 7.3 Compression and Speedup

| Model | Compression | Mean Speedup | Accuracy Change (pp) |
|---|---:|---:|---:|
| Baseline FP32 | 1.00x | 1.00x | 0.00 |
| Pruned FP32 | 2.09x | 1.49x | -0.14 |
| Student FP32 | 9.94x | 1.95x | -0.84 |
| Distilled FP32 | 9.93x | 3.08x | -1.42 |
| Baseline Dynamic INT8 | 3.12x | 0.84x | +0.02 |
| Baseline Static INT8 | 3.97x | 1.10x | +0.01 |
| Pruned Dynamic INT8 | 7.23x | 1.43x | -0.14 |
| Pruned Static INT8 | 8.23x | 1.38x | -0.13 |
| Distilled Dynamic INT8 | 33.41x | 2.63x | -1.52 |
| Student Dynamic INT8 | 33.43x | 1.59x | -0.83 |

### 7.4 Results and Discussion

The baseline dynamic INT8 model achieves the highest
observed classification accuracy of 92.32%.

The dynamic INT8 student achieves the highest
compression ratio of 33.43x.

The FP32 distilled model achieves the lowest
measured mean latency of 0.251398 ms.

The structured pruned static INT8 model provides
an attractive balance between model size and
classification accuracy.

It achieves:

- Accuracy: 92.17%.
- Model size: 0.485525 MB.
- Compression ratio: 8.23x.
- Mean speedup: 1.38x.
- Accuracy reduction: 0.13 percentage points.

Dynamic quantization does not consistently improve
latency across all model configurations.

For example, the baseline dynamic INT8 model is
slower than the FP32 baseline in the combined
experiment.

The distilled and ordinary student models share
the same architecture. Their measured latency
difference should not be attributed directly
to knowledge distillation without repeated
controlled measurements.

### 7.5 Accuracy and Efficiency Trade-offs

![Accuracy versus latency](results/combined_optimization/accuracy_latency_tradeoff.png)

![Accuracy versus size](results/combined_optimization/accuracy_size_tradeoff.png)

![Compression comparison](results/combined_optimization/compression_comparison.png)

![Speedup comparison](results/combined_optimization/speedup_comparison.png)

## 8. Deployment Recommendations

Model selection depends on the available hardware,
memory budget, accuracy requirements, and latency
constraints.

| Platform | Recommended Candidate | Accuracy | Size |
|---|---|---:|---:|
| Cloud | Baseline FP32 / ONNX | 92.30% | 3.99 MB |
| Edge | Pruned Static INT8 | 92.17% | 0.486 MB |
| Mobile | Student Dynamic INT8 | 91.47% | 0.119 MB |
| TinyML | Student Dynamic INT8 candidate | 91.47% | 0.119 MB |

### 8.1 Cloud

Cloud environments generally provide more memory
and computational resources.

The FP32 teacher or its ONNX representation is a
reasonable choice when accuracy and runtime
portability are priorities.

### 8.2 Edge

The structured pruned static INT8 model offers
high classification accuracy with a substantial
reduction in model storage.

It is a suitable candidate for resource-constrained
edge systems with compatible quantized operators.

### 8.3 Mobile

The dynamic INT8 student model provides a compact
checkpoint with competitive classification accuracy.

A mobile-compatible runtime and device-specific
performance evaluation would be required.

### 8.4 TinyML

The dynamic INT8 student checkpoint is the
smallest evaluated model.

However, checkpoint size alone does not establish
TinyML compatibility.

Microcontroller deployment requires compatible
operators, suitable runtime conversion, sufficient
flash memory, activation memory, and working RAM.

A fully integer quantized student model may be
more appropriate for future microcontroller
deployment.

No Cloud, Edge, Mobile, or TinyML target hardware
was directly tested in this laboratory.

These recommendations are based on the measured
CPU results and model storage requirements.

## 9. Task 6 – Individual Project Baseline

### 9.1 Project Description

**Project Title:** AI-Based Personal Finance Assistant

The project aims to develop an intelligent assistant
that categorizes financial transactions and supports
personal spending analysis.

The planned system includes:

- Automatic transaction classification.
- Monthly spending analysis.
- Budget monitoring.
- Savings recommendations.
- INT8 model optimization.
- Streamlit user interface.

The current laboratory milestone focuses on the
data pipeline and FP32 classification baseline.

### 9.2 Initial Dataset – Experiment V1

The first experiment uses the Personal Finance
Data dataset from Kaggle.

The dataset contains 1,500 synthetic transactions
with five attributes:

- Date.
- Transaction Description.
- Category.
- Amount.
- Type.

No missing values or duplicate rows were found.

A total of 1,222 transactions labeled as expenses
were selected for classification.

The source dataset contains a Salary category
marked as an expense. The original source labels
were retained for this baseline experiment.

### 9.3 V1 Data Pipeline

The preprocessing pipeline includes:

- Missing-value inspection.
- Duplicate removal.
- Date conversion.
- Numerical amount conversion.
- Text normalization.
- Word-level TF-IDF.
- StandardScaler.
- LabelEncoder.
- Stratified train, validation, and test splitting.

| Split | Samples |
|---|---:|
| Training | 855 |
| Validation | 183 |
| Test | 184 |

The model receives 1,003 input features,
consisting of 1,000 TF-IDF features and
three numerical features.

The numerical features are logarithmic absolute
transaction amount, month, and day of the week.

The vectorizer, scaler, and label encoder are
fitted using the training split only.

### 9.4 V1 Model Configuration

| Setting | Value |
|---|---|
| Architecture | 1003-128-64-8 |
| Parameters | 137,288 |
| Epochs | 50 |
| Batch size | 32 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Dropout | 0.20 |
| Loss function | Cross-Entropy |
| Best epoch | 4 |

### 9.5 V1 Baseline Results

| Metric | Result |
|---|---:|
| Validation accuracy | 17.49% |
| Test accuracy | 13.59% |
| Majority-class baseline | 13.59% |
| Test loss | 2.081215 |
| Macro F1-score | 0.044710 |
| Weighted F1-score | 0.047412 |
| Model size (MB) | 0.552641 |
| Mean latency (ms) | 0.043547 |
| Median latency (ms) | 0.043083 |
| Training time (seconds) | 1.853 |

The final training accuracy reaches 100%, while
validation accuracy remains low.

This indicates severe overfitting.

The selected model performs at the same accuracy
as the majority-class baseline on the test split.

The results suggest that the original dataset
provides insufficient useful relationships
between transaction descriptions and category
labels for this classification approach.

The experiment is retained to document the
initial model development process.

![V1 accuracy curve](individual_project/results/accuracy_curve.png)

![V1 loss curve](individual_project/results/loss_curve.png)

### 9.6 Improved Dataset – Experiment V2

The second experiment uses US Bank Transaction
Categories v2 from Hugging Face.

This dataset contains synthetic bank transaction
descriptions and corresponding category labels.

The dataset provides more realistic descriptions
for text classification, but does not contain
transaction dates or amounts.

Consequently, V2 focuses on debit transaction
categorization rather than complete financial
analysis.

### 9.7 V2 Data Preparation

| Metric | Result |
|---|---:|
| Original transactions | 68,000 |
| Missing values | 0 |
| Original duplicate rows | 22,298 |
| Debit transactions | 60,007 |
| Ambiguous rows removed | 37 |
| Cleaned transactions | 36,119 |
| Number of classes | 16 |
| Input features | 4,000 |

The preprocessing steps include:

1. Text normalization.
2. Debit transaction selection.
3. Removal of debit prefixes.
4. Removal of conflicting category labels.
5. Removal of duplicated descriptions.
6. Category frequency filtering.
7. Stratified data splitting.
8. Character-level TF-IDF.
9. Label encoding.

Character-level TF-IDF uses:

- Character n-grams: 3 to 5.
- Maximum features: 4,000.
- Minimum document frequency: 2.
- Sublinear term frequency.

The feature extractor and label encoder are
fitted using the training data only.

Exact normalized transaction descriptions do
not overlap between the three dataset splits.

### 9.8 V2 Dataset Splitting

| Split | Samples |
|---|---:|
| Training | 25,283 |
| Validation | 5,418 |
| Test | 5,418 |
| Total | 36,119 |

### 9.9 Category Distribution

| Category | Samples |
|---|---:|
| Shopping | 3,674 |
| Restaurants | 3,472 |
| Groceries | 3,388 |
| Insurance | 2,885 |
| Utilities | 2,865 |
| Transportation | 2,778 |
| Personal Care | 2,044 |
| Travel | 2,019 |
| Subscription | 1,971 |
| Healthcare | 1,969 |
| Entertainment | 1,839 |
| Rent | 1,605 |
| Transfer | 1,577 |
| Education | 1,477 |
| Mortgage | 1,375 |
| Fees | 1,181 |

![Category distribution](individual_project/v2/results/category_distribution.png)

![Dataset split](individual_project/v2/results/dataset_split.png)

### 9.10 V2 Model Architecture

The baseline model is a Multi-Layer Perceptron.

Architecture:

Input layer: 4,000 features

Hidden layer 1:
- 128 neurons
- ReLU activation
- Dropout 0.20

Hidden layer 2:
- 64 neurons
- ReLU activation
- Dropout 0.20

Output layer:
- 16 transaction categories

The network contains 521,424 trainable parameters.

### 9.11 V2 Training Configuration

| Setting | Value |
|---|---|
| Precision | FP32 |
| Epochs | 30 |
| Batch size | 128 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Loss function | Cross-Entropy |
| CPU threads | 4 |
| Seed | 42 |
| Selected epoch | 19 |

Model selection is based on the minimum
validation loss.

The test split is evaluated using the selected
checkpoint.

### 9.12 V2 Baseline Results

| Metric | Result |
|---|---:|
| Validation accuracy | 98.21% |
| Test accuracy | 97.90% |
| Majority-class baseline | 10.17% |
| Test loss | 0.081145 |
| Macro F1-score | 0.980423 |
| Weighted F1-score | 0.978895 |
| Macro precision | 0.981062 |
| Macro recall | 0.979987 |
| Training time (seconds) | 31.763 |
| Model size (bytes) | 2,089,345 |
| Model size (MB) | 2.089345 |
| Mean latency (ms) | 0.087978 |
| Median latency (ms) | 0.086875 |
| P95 latency (ms) | 0.090002 |
| P99 latency (ms) | 0.134258 |

The inference benchmark uses one preprocessed
test sample, 50 warm-up iterations, and
1,000 measured iterations.

The latency measurement covers the neural
network forward pass only.

![V2 accuracy curve](individual_project/v2/results/accuracy_curve.png)

![V2 loss curve](individual_project/v2/results/loss_curve.png)

![Confusion matrix](individual_project/v2/results/confusion_matrix.png)

### 9.13 Project Success Metrics

| Requirement | Target | V2 Result | Status |
|---|---:|---:|---|
| Classification accuracy | >= 90% | 97.90% | Met |
| Model-only mean latency | <= 50 ms | 0.088 ms | Met |
| Model size | <= 5 MB | 2.089 MB | Met |

All three numerical baseline targets were achieved
under the evaluated experimental conditions.

### 9.14 Comparison of V1 and V2

| Metric | V1 | V2 |
|---|---:|---:|
| Original transactions | 1,500 | 68,000 |
| Cleaned classification records | 1,222 | 36,119 |
| Input features | 1,003 | 4,000 |
| Classes | 8 | 16 |
| Parameters | 137,288 | 521,424 |
| Test accuracy | 13.59% | 97.90% |
| Macro F1-score | 0.0447 | 0.9804 |
| Model size (MB) | 0.553 | 2.089 |
| Mean latency (ms) | 0.0435 | 0.0880 |

V2 provides a more promising baseline for further
project development.

However, the experiments use different datasets,
features, and category definitions.

The observed differences cannot be attributed
solely to a change in model architecture or
preprocessing.

Both experiments are preserved for transparency.

### 9.15 Individual Project Limitations

The V2 dataset contains synthetic US bank
transaction descriptions.

Although exact normalized descriptions do not
overlap between dataset splits, similar merchant
names and generated transaction templates may
appear in multiple splits.

Therefore, the measured test accuracy may
overestimate generalization to unfamiliar merchants
or real banking environments.

The dataset does not contain transaction amounts
or dates. These fields must be provided separately
for future budget calculations.

Debit transactions also include transfers, which
should not automatically be counted as consumer
expenses.

The reported model size excludes the preprocessing
pipeline and application dependencies.

The reported latency excludes text preprocessing,
model loading, user interface processing, and
other application operations.

The finance model has not yet been quantized.
The Streamlit interface and full budget management
features remain future development tasks.

### 9.16 Planned Optimization

The next project stage will investigate dynamic
INT8 quantization of the FinanceMLP linear layers.

The original FP32 model and optimized INT8 model
will be compared using:

- Classification accuracy.
- Macro F1-score.
- Model size.
- Inference latency.
- Compression ratio.
- Accuracy change.

A future evaluation should also include unseen
merchant groups and independently collected
realistic transaction descriptions.

## 10. General Limitations

The laboratory evaluates inference on a single
Apple Silicon CPU environment.

Latency results may vary due to background
processes, CPU scheduling, runtime behavior,
and thermal conditions.

The quantization experiments demonstrate storage
reduction but do not establish guaranteed
inference acceleration.

The isolated and combined quantization experiments
produce different timing results.

The ONNX comparison uses one CPU thread, while
the other Fashion-MNIST experiments use four
threads. Their absolute latencies should not be
compared without accounting for this difference.

PyTorch issued deprecation warnings for its eager
quantization APIs and legacy ONNX exporter.

The QNNPACK backend also reported a reduce_range
warning during dynamic quantization.

These warnings did not prevent successful
execution in the tested environment.

## 11. Conclusion

Laboratory 08 demonstrates the effects of manual
quantization, dynamic quantization, static
quantization, ONNX export, and combined model
optimization.

Per-channel quantization produces lower weight
reconstruction error than per-tensor quantization.

Dynamic and static INT8 quantization substantially
reduce model storage while preserving teacher
classification accuracy.

The ONNX model successfully passes numerical
validation on all 10,000 test images.

Combined optimization achieves compression ratios
up to approximately 33.43x.

The structured pruned static INT8 model provides
a strong accuracy and model size trade-off.

For the individual project, two baseline experiments
were conducted.

The first experiment revealed severe overfitting
and dataset quality limitations.

The second experiment achieved 97.90% test accuracy,
2.089 MB model storage, and 0.088 ms mean model-only
inference latency.

The V2 model provides a promising FP32 baseline
for future quantization experiments and financial
assistant development.

Further testing is required before making claims
about real-world financial classification or
deployment on resource-constrained hardware.

## 12. References

1. Vistula University, Machine Learning,
   Laboratory 08 Manual.

2. Vijay Janapa Reddi, Introduction to Machine
   Learning Systems: Principles and Practices
   of Engineering Artificially Intelligent Systems.

3. Fashion-MNIST:
   https://github.com/zalandoresearch/fashion-mnist

4. PyTorch Documentation:
   https://pytorch.org/docs/stable/

5. ONNX Documentation:
   https://onnx.ai/

6. ONNX Runtime Documentation:
   https://onnxruntime.ai/docs/

7. Personal Finance Data:
   https://www.kaggle.com/datasets/ramyapintchy/personal-finance-data

8. US Bank Transaction Categories v2:
   https://huggingface.co/datasets/DoDataThings/us-bank-transaction-categories-v2