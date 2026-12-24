# Lab 11 - Robust, Secure and Responsible AI

Saliha Zeynep Cire | Student ID: 74149

## Completed Tasks

- Corruption robustness
- FGSM attack and adversarial training
- Adult fairness analysis
- Intersectional reweighting
- Model card
- Miras AI project hardening

## Main Results

- Fashion-MNIST clean accuracy: 92.30%
- FGSM improvement at epsilon 0.05: 22.35 pp
- Miras AI clean accuracy: 90.23%
- Miras AI severe-noise improvement: 50.28 pp

## Reproduce Experiments

From the repository root:

    python lab11/corruption_test.py
    python lab11/fgsm_experiment.py
    python lab11/fairness_analysis.py

Individual project:

    python lab11/individual_project/project_robustness.py
    python lab11/individual_project/harden_model.py

The project experiments require the TTY-20
dataset prepared in Lab 8.

The original checkpoints are loaded from Lab 10.

## Documentation

- [Lab report](report.md)
- [Model card](model_card.md)
- [Project hardening notes](individual_project/HARDENING.md)

## Evidence

- [Corruption curves](results/corruption_curves.png)
- [FGSM comparison](results/fgsm_robustness.png)
- [Fairness comparison](results/fairness_comparison.png)
- [Miras AI hardening](individual_project/results/hardening_comparison.png)
