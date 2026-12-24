# Model Card - Fashion-MNIST TeacherCNN

## Model Details

- Student: Saliha Zeynep Cire
- Student ID: 74149
- Architecture: TeacherCNN
- Parameters: 997,434
- Precision: FP32
- Framework: PyTorch
- Device: CPU

## Intended Use

Educational clothing image classification,
robustness experiments and adversarial defence
evaluation. Not intended for safety-critical
or consequential decisions.

## Data

Fashion-MNIST contains 60,000 training and
10,000 test images across ten clothing classes.
Images are grayscale with a resolution of 28 x 28.

Corruptions and FGSM perturbations were applied
to raw pixels in [0,1] before normalization
to [-1,1].

## Corruption Performance

| Corruption | Severity | Accuracy |
| --- | --- | --- |
| Gaussian Noise | 0.0 | 92.30% |
| Gaussian Noise | 0.05 | 90.09% |
| Gaussian Noise | 0.1 | 86.42% |
| Gaussian Noise | 0.2 | 73.68% |
| Gaussian Blur | 0.0 | 92.30% |
| Gaussian Blur | 1.0 | 85.79% |
| Gaussian Blur | 2.0 | 53.30% |
| Brightness | 0.5 | 87.37% |
| Brightness | 0.75 | 91.19% |
| Brightness | 1.0 | 92.30% |
| Brightness | 1.25 | 91.40% |
| Brightness | 1.5 | 90.29% |

## Adversarial Performance

| Epsilon | Baseline | Defended | Change (pp) |
| --- | --- | --- | --- |
| 0.0 | 92.30% | 91.89% | -0.41 |
| 0.01 | 79.33% | 84.97% | +5.64 |
| 0.02 | 65.65% | 79.43% | +13.78 |
| 0.03 | 55.60% | 74.32% | +18.72 |
| 0.05 | 43.33% | 65.68% | +22.35 |
| 0.1 | 29.44% | 45.87% | +16.43 |

Adversarial fine-tuning used three epochs,
Adam, learning rate 0.0001, and 50% clean
plus 50% adversarial samples.

Training epsilon: 0.03.

## Limitations

- Sensitivity to strong image corruption.
- Reduced accuracy under stronger FGSM attacks.
- No certified adversarial robustness.
- Limited generalization to real-world photographs.
- Confidence scores are not guaranteed to be calibrated.

## Ethical Considerations

The model must be used within its documented
scope. Fashion-MNIST does not contain appropriate
demographic attributes for group fairness analysis.

A separate Adult dataset experiment evaluates
fairness and its trade-offs. Those findings do
not establish fairness for this image classifier.

## Responsible Deployment

Validate inputs, reject invalid values, monitor
performance degradation, maintain checkpoint
integrity, and document model limitations.
