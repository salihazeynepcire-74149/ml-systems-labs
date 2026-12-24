# Miras AI - Individual Project Hardening

Student: Saliha Zeynep Cire (74149)

## Model and Dataset

- Architecture: MobileNetV3-Small
- Dataset: TTY-20
- Classes: 20 Turkish cultural heritage landmarks
- Training images: 3328
- Validation images: 721
- Test images: 706

## Identified Weakness

The validation experiments identified
Gaussian noise as the most serious corruption.

- Clean validation accuracy: 87.93%
- Severe noise accuracy: 25.10%
- Accuracy degradation: 62.83 pp

## Error Slice Analysis

Worst classes under severe Gaussian noise:

| Class | Samples | Accuracy | Most confused with |
| --- | --- | --- | --- |
| bodrum_kalesi | 27 | 0.00% | galata_kulesi |
| celsus_kutuphanesi | 38 | 0.00% | ayasofya |
| ishak_pasa_sarayi | 35 | 0.00% | nemrut_dagi |
| kapadokya_peribacalari | 38 | 0.00% | sumela_manastiri |
| mevlana_muzesi | 33 | 3.03% | ayasofya |

## Mitigation

Targeted Gaussian noise augmentation using
50% clean and 50% noisy training images.

Noise levels: 0.05, 0.10 and 0.20.

The model was fine-tuned using AdamW,
learning rate 0.0001, for three epochs.

Checkpoint selection used validation clean
and severe-noise accuracy with weights
0.6 and 0.4 respectively.

Selected epoch: 3.

## Held-Out Test Results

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

Severe-noise accuracy improved by
50.28 percentage points.

Clean accuracy changed by
+0.85 percentage points.

Checkpoint size: 6.28 MB.

## Remaining Limitations

Severe blur remains challenging despite
its improvement. Low-brightness accuracy
and clean top-3 accuracy decreased slightly.

The model recognizes only the 20 supported
landmark categories. It should not be used
as an authoritative historical identification
system.

The original Lab 10 deployment is preserved.
The hardened checkpoint is a separate artifact.
Latency was not re-benchmarked in Lab 11.

## Evidence

- [Validation curves](results/validation_robustness.png)
- [Validation error slices](results/validation_error_slices.csv)
- [Test error slices](results/test_error_slices.csv)
- [Hardening comparison](results/hardening_comparison.png)
- [Training history](results/hardening_training_history.csv)
