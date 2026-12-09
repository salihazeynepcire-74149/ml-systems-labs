# Hidden Technical Debt in Machine Learning Systems

## 1. Training-Serving Skew

Risk:
Differences between training and inference preprocessing
can reduce prediction accuracy.

Example:
Training uses normalized Fashion-MNIST images in the
range [-1, 1]. Incorrect API normalization may produce
unexpected predictions.

Mitigation:
- Maintain a consistent preprocessing specification.
- Validate input shape, data type and numerical range.
- Run automated preprocessing and regression tests.

## 2. Data Dependencies and Distribution Drift

Risk:
The deployed model depends on the characteristics of
its original training dataset.

Changes in brightness or image quality can reduce
classification accuracy without changes to model code.

Experimental evidence:
- Normal accuracy: 93.00%.
- Brightness-shift accuracy: 80.50%.
- Accuracy decrease: 12.50 percentage points.

Mitigation:
- Monitor incoming data distributions.
- Apply statistical drift detection.
- Maintain versioned datasets and checkpoints.
- Establish retraining and rollback policies.

## Remaining Limitations

- Local JSONL logging is not a distributed monitoring system.
- Log retention and rotation are not automated.
- Mean pixel intensity cannot detect every type of drift.
- Ground-truth labels are required for accuracy monitoring.
- Load testing was performed before monitoring integration.

## Reference

Sculley et al. (2015).
Hidden Technical Debt in Machine Learning Systems.
Advances in Neural Information Processing Systems.
