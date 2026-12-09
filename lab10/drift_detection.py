import numpy as np
from scipy.stats import ks_2samp


def detect_drift(reference, current, threshold=0.01):
    reference = np.asarray(reference)
    current = np.asarray(current)

    if len(reference) == 0 or len(current) == 0:
        raise ValueError("Empty distribution")

    statistic, p_value = ks_2samp(
        reference, current
    )

    return {
        "reference_samples": len(reference),
        "current_samples": len(current),
        "reference_mean": float(reference.mean()),
        "current_mean": float(current.mean()),
        "ks_statistic": float(statistic),
        "p_value": float(p_value),
        "threshold": threshold,
        "drift_detected": bool(p_value < threshold),
        "status": "ALERT" if p_value < threshold else "NORMAL"
    }
