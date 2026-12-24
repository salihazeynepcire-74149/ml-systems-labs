from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

sys.path.insert(
    0, str(BASE_DIR.parent / "lab04" / "src")
)

from functional_core.pure_transforms import (
    compute_train_statistics,
    apply_learned_priors,
    derive_analytical_features
)

SEED = 74149

SENSITIVE = ["sex", "race"]

NUM_COLS = [
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week"
]

CAT_COLS = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "native-country"
]


def load_data():
    dataset = fetch_openml(
        name="adult",
        version=2,
        as_frame=True,
        parser="auto"
    )

    df = dataset.frame.copy()

    if "class" in df.columns:
        df = df.rename(columns={"class": "income"})

    labels = (
        df["income"]
        .astype(str)
        .str.strip()
        .str.rstrip(".")
    )

    assert set(labels.unique()) == {"<=50K", ">50K"}

    y = (labels == ">50K").astype(int)
    X = df.drop(columns=["income"])

    X_train, X_test, y_train, y_test = (
        train_test_split(
            X,
            y,
            test_size=0.30,
            random_state=SEED,
            stratify=y
        )
    )

    train = pd.concat(
        [X_train, y_train.rename("income")],
        axis=1
    ).drop_duplicates()

    X_train = train.drop(columns=["income"])
    y_train = train["income"]

    train_groups = (
        X_train[SENSITIVE]
        .astype("string")
        .apply(lambda x: x.str.strip())
        .replace("?", "Unknown")
        .fillna("Unknown")
    )

    test_groups = (
        X_test[SENSITIVE]
        .astype("string")
        .apply(lambda x: x.str.strip())
        .replace("?", "Unknown")
        .fillna("Unknown")
    )

    X_train = X_train.drop(columns=SENSITIVE)
    X_test = X_test.drop(columns=SENSITIVE)

    priors = compute_train_statistics(
        X_train, NUM_COLS, CAT_COLS
    )

    X_train = apply_learned_priors(
        X_train, priors, NUM_COLS, CAT_COLS
    )

    X_test = apply_learned_priors(
        X_test, priors, NUM_COLS, CAT_COLS
    )

    X_train = derive_analytical_features(X_train)
    X_test = derive_analytical_features(X_test)

    numeric = NUM_COLS + [
        "capital_net",
        "hours_per_age"
    ]

    scaler = StandardScaler()

    train_num = scaler.fit_transform(
        X_train[numeric]
    )

    test_num = scaler.transform(
        X_test[numeric]
    )

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    train_cat = encoder.fit_transform(
        X_train[CAT_COLS]
    )

    test_cat = encoder.transform(
        X_test[CAT_COLS]
    )

    X_train = np.hstack([train_num, train_cat])
    X_test = np.hstack([test_num, test_cat])

    return (
        X_train,
        X_test,
        y_train.to_numpy(),
        y_test.to_numpy(),
        train_groups,
        test_groups
    )


def calculate_weights(groups, labels):
    joint_groups = (
        groups["sex"] + " | " + groups["race"]
    )

    table = pd.DataFrame({
        "group": joint_groups.to_numpy(),
        "label": labels
    })

    n = len(table)

    group_count = table.groupby(
        "group"
    )["label"].transform("size")

    label_count = table.groupby(
        "label"
    )["group"].transform("size")

    joint_count = table.groupby(
        ["group", "label"]
    )["label"].transform("size")

    weights = (
        group_count * label_count
        / (n * joint_count)
    ).to_numpy(dtype=float)

    return weights / weights.mean()


def group_metrics(y_true, y_pred, groups, model_name):
    rows = []

    for attribute in SENSITIVE:
        values = groups[attribute].to_numpy()

        for group in sorted(set(values)):
            mask = values == group

            actual = y_true[mask]
            predicted = y_pred[mask]

            tp = int(
                ((actual == 1) & (predicted == 1)).sum()
            )

            tn = int(
                ((actual == 0) & (predicted == 0)).sum()
            )

            fp = int(
                ((actual == 0) & (predicted == 1)).sum()
            )

            fn = int(
                ((actual == 1) & (predicted == 0)).sum()
            )

            rows.append({
                "model": model_name,
                "attribute": attribute,
                "group": str(group),
                "samples": len(actual),
                "accuracy": float((actual == predicted).mean()),
                "positive_rate": float((predicted == 1).mean()),
                "TPR": tp / (tp + fn) if tp + fn else np.nan,
                "FPR": fp / (fp + tn) if fp + tn else np.nan,
                "TP": tp,
                "TN": tn,
                "FP": fp,
                "FN": fn
            })

    return rows


def fairness_gaps(df):
    rows = []

    for (model, attribute), group in df.groupby(
        ["model", "attribute"]
    ):
        dp = (
            group["positive_rate"].max()
            - group["positive_rate"].min()
        )

        tpr_gap = (
            group["TPR"].max()
            - group["TPR"].min()
        )

        fpr_gap = (
            group["FPR"].max()
            - group["FPR"].min()
        )

        rows.append({
            "model": model,
            "attribute": attribute,
            "demographic_parity_difference": dp,
            "TPR_difference": tpr_gap,
            "FPR_difference": fpr_gap,
            "equalized_odds_difference": max(
                tpr_gap, fpr_gap
            )
        })

    return pd.DataFrame(rows)


def main():
    print("=" * 65)
    print("LAB 11 - TASK 3: FAIRNESS ANALYSIS")
    print("Student: Saliha Zeynep Cire - 74149")
    print("Dataset: Adult")
    print("=" * 65)

    (
        X_train, X_test,
        y_train, y_test,
        train_groups, test_groups
    ) = load_data()

    print("Training samples:", len(y_train))
    print("Test samples:", len(y_test))
    print("Sensitive features excluded: sex, race")

    baseline = LogisticRegression(
        max_iter=1000,
        random_state=SEED
    )

    baseline.fit(X_train, y_train)
    pred_base = baseline.predict(X_test)

    weights = calculate_weights(
        train_groups, y_train
    )

    mitigated = LogisticRegression(
        max_iter=1000,
        random_state=SEED
    )

    mitigated.fit(
        X_train,
        y_train,
        sample_weight=weights
    )

    pred_mitigated = mitigated.predict(X_test)

    rows = group_metrics(
        y_test,
        pred_base,
        test_groups,
        "Baseline"
    )

    rows.extend(group_metrics(
        y_test,
        pred_mitigated,
        test_groups,
        "Reweighted"
    ))

    evaluation = pd.DataFrame(rows)
    gaps = fairness_gaps(evaluation)

    overall = pd.DataFrame([
        {
            "model": name,
            "accuracy": accuracy_score(y_test, predictions),
            "f1": f1_score(y_test, predictions)
        }
        for name, predictions in [
            ("Baseline", pred_base),
            ("Reweighted", pred_mitigated)
        ]
    ])

    evaluation.to_csv(
        RESULTS_DIR / "fairness_group_metrics.csv",
        index=False
    )

    gaps.to_csv(
        RESULTS_DIR / "fairness_gaps.csv",
        index=False
    )

    overall.to_csv(
        RESULTS_DIR / "fairness_overall.csv",
        index=False
    )

    summary = {
        "student_id": SEED,
        "dataset": "Adult",
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "mitigation": "Intersectional reweighting",
        "sensitive_predictors_excluded": SENSITIVE,
        "minimum_weight": float(weights.min()),
        "maximum_weight": float(weights.max()),
        "mean_weight": float(weights.mean()),
        "overall": overall.to_dict(orient="records"),
        "fairness": gaps.to_dict(orient="records")
    }

    (RESULTS_DIR / "fairness_summary.json").write_text(
        json.dumps(summary, indent=4)
    )

    print("\nOVERALL PERFORMANCE")
    print(overall.round(4).to_string(index=False))

    print("\nGROUP PERFORMANCE")
    print(
        evaluation[
            ["model", "attribute", "group", "samples",
             "accuracy", "positive_rate", "TPR", "FPR"]
        ].round(4).to_string(index=False)
    )

    print("\nFAIRNESS GAPS")
    print(gaps.round(4).to_string(index=False))

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    metrics = [
        "demographic_parity_difference",
        "equalized_odds_difference"
    ]

    titles = [
        "Demographic Parity Difference",
        "Equalized Odds Difference"
    ]

    x = np.arange(len(SENSITIVE))
    width = 0.34

    for ax, metric, title in zip(
        axes, metrics, titles
    ):
        for index, (name, color) in enumerate([
            ("Baseline", "#dc2626"),
            ("Reweighted", "#059669")
        ]):
            values = (
                gaps[gaps["model"] == name]
                .set_index("attribute")
                .loc[SENSITIVE, metric]
                .to_numpy() * 100
            )

            bars = ax.bar(
                x + (index - 0.5) * width,
                values,
                width,
                color=color,
                label=name
            )

            ax.bar_label(
                bars,
                fmt="%.2f",
                padding=3
            )

        ax.set_title(title)
        ax.set_xticks(x, ["Sex", "Race"])
        ax.set_ylabel("Gap (percentage points)")
        ax.set_ylim(
            0, max(10, ax.get_ylim()[1] * 1.15)
        )
        ax.grid(axis="y", alpha=0.2)
        ax.legend()

    fig.suptitle(
        "Adult Dataset Fairness Analysis | 74149",
        fontweight="bold"
    )

    fig.tight_layout()

    fig.savefig(
        RESULTS_DIR / "fairness_comparison.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nTASK 3 COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
