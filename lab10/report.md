# Lab 10 - Experimental Report

**Student:** Saliha Zeynep Cire (74149)

## 1. Objective

The objective is to deploy a trained image classifier
as an inference service and evaluate its reliability,
performance and behavior under distribution drift.

## 2. Model Verification

The FP32 TeacherCNN checkpoint from Lab 8 was reused
without retraining. Strict checkpoint loading and
output validation were performed successfully.

The model contains 997,434 parameters and produces
ten class probabilities.

## 3. API Implementation

FastAPI loads the model during application startup.
The prediction endpoint validates image dimensions,
numerical range and input structure.

Invalid requests return HTTP 400.

## 4. Automated Tests

Fifteen preprocessing and API tests were implemented,
together with one accuracy regression test.

Final local result: 16 passed, 0 failed.

The regression experiment produced 929 correct
predictions out of 1,000 samples.

Accuracy: 92.90%.
Required minimum: 90.30%.

The acceptance threshold was exceeded by
2.60 percentage points.

The difference from the Lab 8 baseline is
0.60 percentage points. Different evaluation sample
sizes prevent interpreting this as a proven improvement.

## 5. Load Testing

Each valid Locust experiment ran for 30 seconds.

| Users | Requests | Failures | P50 ms | P95 ms | P99 ms | RPS |
|------:|---------:|---------:|-------:|-------:|-------:|----:|
| 1 | 188 | 0 | 7 | 10 | 20 | 6.34 |
| 10 | 1880 | 0 | 6 | 12 | 20 | 63.12 |
| 50 | 9671 | 0 | 2 | 7 | 40 | 324.80 |
| 100 | 19230 | 0 | 2 | 9 | 88 | 645.44 |

Total valid requests: 30,969.
Total failures in valid experiments: 0.

An initial ten-user experiment used an incorrect
server address and produced 1,916 failed requests.
It was excluded and repeated using the correct address.

Throughput increased with concurrent users.
However, P99 latency increased to 88 ms at 100 users,
indicating increased tail latency.

## 6. Comparison with Lab 9

Lab 9 offline inference latency:

- P50: approximately 0.279 ms
- P95: approximately 0.403 ms
- P99: approximately 0.484 ms

Lab 10 additionally includes HTTP communication,
JSON processing, input validation and response
serialization.

Therefore, the offline and online measurements
represent different measurement boundaries.

![Latency comparison](results/load_testing/lab09_comparison.png)

![Latency percentiles](results/load_testing/latency_percentiles.png)

![Throughput](results/load_testing/throughput.png)

## 7. Continuous Integration

A GitHub Actions workflow was prepared to verify
model artifacts and execute automated tests.

Both applications passed their local test suites.
Remote successful and intentional failure runs
remain pending.

## 8. Monitoring and Drift Detection

Request metadata is recorded in JSONL format.

The training reference contains 1,000 samples.
Two scenarios containing 200 test images each
were evaluated using the deployed API.

The brightness-shift scenario adds 0.8 to normalized
pixel values and clips the results to [-1, 1].

| Metric | Normal | Brightness shift |
|--------|-------:|-----------------:|
| Samples | 200 | 200 |
| Accuracy | 93.00% | 80.50% |
| Mean confidence | 97.04% | 84.60% |
| KS statistic | 0.044 | 0.917 |
| Status | NORMAL | ALERT |

The normal scenario produced no drift alert.
The shifted scenario produced a statistically
significant alert at the 0.01 threshold.

Accuracy decreased by 12.50 percentage points.

![Drift distribution](results/monitoring/drift_distribution.png)

![Drift performance](results/monitoring/drift_performance.png)

## 9. Retraining Policy

A retraining review should be initiated when drift
persists for three consecutive days or verified
accuracy drops below 87.30%.

A candidate model must pass regression and API
tests before replacing the current checkpoint.

## 10. Hidden Technical Debt

The laboratory addresses training-serving skew
and data dependencies through preprocessing
validation, regression testing, input monitoring
and a documented retraining policy.

## 11. Individual Project

Miras AI deploys a MobileNetV3-Small model for
recognition of 20 Turkish historical landmarks.

- Baseline test accuracy: 89.38%
- Baseline top-3 accuracy: 97.03%
- Macro F1: 89.22%
- Model size: 6.28 MB
- Automated API tests: 9/9 passed
- Manual demonstration: 5/5 correct predictions

The five demonstration images are not a replacement
for the original 706-image test dataset.

## 12. Conclusion

The experiments demonstrate successful local model
serving, automated validation, concurrent API testing
and statistical drift detection.

A total of 25 automated tests passed across the
two applications.

Future work includes verified remote CI execution,
production monitoring, public deployment and
automated retraining workflows.
