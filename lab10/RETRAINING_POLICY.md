# Model Retraining Policy

## Monitoring Strategy

- Monitor normalized mean pixel intensity.
- Compare incoming data with 1,000 training reference samples.
- Use the two-sample Kolmogorov-Smirnov test.
- Generate a drift alert when p-value is below 0.01.
- Review daily windows with at least 200 valid predictions.

## Retraining Triggers

Initiate a retraining review when either condition occurs:

1. Data drift is detected for three consecutive days.
2. Verified accuracy decreases by more than five
   percentage points compared with the Lab 8 baseline.

Baseline accuracy: 92.30%.
Accuracy trigger: below 87.30%.

Accuracy monitoring requires verified ground-truth labels.
Prediction confidence alone is not an accuracy measurement.

## Retraining Procedure

1. Investigate the cause of the detected drift.
2. Collect and validate new representative labeled data.
3. Retrain the model using a versioned dataset.
4. Evaluate the candidate on the fixed regression dataset.
5. Require accuracy of at least 90.30%.
6. Run API, preprocessing and regression tests.
7. Compare latency and model size.
8. Deploy the candidate only after successful validation.
9. Keep the previous checkpoint available for rollback.

## Experimental Evidence

Normal scenario accuracy: 93.00%.
Brightness-shift scenario accuracy: 80.50%.

The simulated shift exceeds the accuracy-drop trigger.
It demonstrates the need for a retraining review.

## Limitations

This laboratory uses controlled drift simulations.
Daily scheduling and automatic retraining are not implemented.
Retraining and deployment approval remain manual.
