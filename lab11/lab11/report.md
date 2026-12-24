# Lab 11 - Robust, Secure and Responsible AI

- Student: Saliha Zeynep Cire
- Student ID: 74149
- Group: 01
- University: Vistula University

## 1. Corruption Robustness

The baseline TeacherCNN model was evaluated
on all 10,000 Fashion-MNIST test images.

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

Severe Gaussian blur was the largest observed
weakness of the Fashion-MNIST baseline.

![Corruption curves](results/corruption_curves.png)

## 2. FGSM Attack and Defence

The FGSM attack used the sign of the input
loss gradient and clipping to [0,1].

Adversarial fine-tuning used epsilon 0.03,
three epochs and a 50/50 clean-adversarial mix.

| Epsilon | Baseline | Defended | Change (pp) |
| --- | --- | --- | --- |
| 0.0 | 92.30% | 91.89% | -0.41 |
| 0.01 | 79.33% | 84.97% | +5.64 |
| 0.02 | 65.65% | 79.43% | +13.78 |
| 0.03 | 55.60% | 74.32% | +18.72 |
| 0.05 | 43.33% | 65.68% | +22.35 |
| 0.1 | 29.44% | 45.87% | +16.43 |

Clean accuracy changed by
-0.41 percentage points.

At epsilon 0.05, robust accuracy improved by
22.35 percentage points.

The results demonstrate a clean-versus-robust
accuracy trade-off. FGSM resistance does not
guarantee resistance to other attacks.

![FGSM results](results/fgsm_robustness.png)

## 3. Adult Dataset Fairness

The functional preprocessing pipeline from
Lab 4 was reused, with sensitive predictors
excluded from model inputs.

- Training samples: 34164
- Test samples: 14653
- Seed: 74149
- Classifier: Logistic Regression
- Mitigation: intersectional reweighting

| Model | Accuracy | F1 |
| --- | --- | --- |
| Baseline | 85.59% | 66.53% |
| Reweighted | 84.67% | 63.56% |

| Model | Attribute | DP difference | EO difference |
| --- | --- | --- | --- |
| Baseline | race | 13.92% | 28.05% |
| Baseline | sex | 17.92% | 10.10% |
| Reweighted | race | 12.52% | 41.63% |
| Reweighted | sex | 9.12% | 13.85% |

Reweighting reduced demographic parity
differences for both sex and race.

However, equalized odds differences increased
for both attributes, and overall accuracy
and F1 decreased.

The results demonstrate competing fairness
objectives rather than universal improvement.

Group sizes differ and some estimates may
be unstable. Proxy discrimination remains
possible even without sensitive predictors.

![Fairness comparison](results/fairness_comparison.png)

[Full group-level accuracy, positive rate, TPR and FPR](results/fairness_group_metrics.csv)

## 4. Model Card

[Model Card](model_card.md)

## 5. Miras AI Project Hardening

The strongest observed validation corruption
was Gaussian noise at sigma 0.20.

The model was improved with targeted noise
augmentation and validation-based checkpoint
selection.

| Corruption | Severity | Baseline | Hardened | Change (pp) |
| --- | --- | --- | --- | --- |
| Brightness | 0.5 | 84.84% | 84.14% | -0.71 |
| Brightness | 0.75 | 88.10% | 88.10% | +0.00 |
| Brightness | 1.0 | 89.38% | 90.23% | +0.85 |
| Brightness | 1.25 | 87.11% | 87.82% | +0.71 |
| Brightness | 1.5 | 84.99% | 86.12% | +1.13 |
| Gaussian Blur | 0.0 | 89.38% | 90.23% | +0.85 |
| Gaussian Blur | 1.0 | 79.04% | 82.72% | +3.68 |
| Gaussian Blur | 2.0 | 50.42% | 58.50% | +8.07 |
| Gaussian Noise | 0.0 | 89.38% | 90.23% | +0.85 |
| Gaussian Noise | 0.05 | 79.18% | 87.68% | +8.50 |
| Gaussian Noise | 0.1 | 56.80% | 84.70% | +27.90 |
| Gaussian Noise | 0.2 | 24.36% | 74.65% | +50.28 |

Clean accuracy improved from
89.38% to
90.23%.

Severe-noise accuracy improved from
24.36% to
74.65%.

![Hardening comparison](individual_project/results/hardening_comparison.png)

[Project hardening notes](individual_project/HARDENING.md)

## 6. Conclusion

Robustness testing exposed weaknesses that
were not visible through clean accuracy alone.

Adversarial training and targeted augmentation
improved robustness. Fairness mitigation
introduced competing outcomes across metrics.

Responsible AI requires transparent documentation,
systematic evaluation, monitoring and explicit
acknowledgement of model limitations.
