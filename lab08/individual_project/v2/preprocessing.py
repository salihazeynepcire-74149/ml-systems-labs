import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder


SEED = 42

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

DATA.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)


def main():

    source = (
        ROOT.parent / "data" /
        "transactions-synthetic.csv"
    )

    df = pd.read_csv(source)

    df.columns = df.columns.str.strip().str.lower()

    original_rows = len(df)
    missing_values = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    print("Original dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("Missing values:", missing_values)
    print("Duplicate rows:", duplicate_rows)

    df = df.dropna(
        subset=["description", "category"]
    ).copy()

    df["description"] = (
        df["description"]
        .astype(str)
        .str.lower()
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )

    df["category"] = (
        df["category"]
        .astype(str)
        .str.strip()
    )

    df = df[
        (df["description"] != "") &
        (df["category"] != "")
    ].copy()

    # Keep debit transactions for expense classification.
    df = df[
        df["description"].str.startswith("[debit]")
    ].copy()

    debit_rows = len(df)

    df["description"] = (
        df["description"]
        .str.replace(r"^\[debit\]\s*", "", regex=True)
        .str.strip()
    )

    df = df[df["description"] != ""].copy()

    # Remove descriptions with conflicting category labels.
    label_counts = df.groupby(
        "description"
    )["category"].nunique()

    ambiguous = label_counts[
        label_counts > 1
    ].index

    ambiguous_rows = int(
        df["description"].isin(ambiguous).sum()
    )

    df = df[
        ~df["description"].isin(ambiguous)
    ]

    df = df.drop_duplicates(
        subset=["description"]
    ).reset_index(drop=True)

    # Keep categories with enough examples for stratification.
    counts = df["category"].value_counts()

    valid_categories = counts[
        counts >= 20
    ].index

    df = df[
        df["category"].isin(valid_categories)
    ].reset_index(drop=True)

    print("\nCleaned debit transactions:", len(df))

    print("\nCategory distribution:")
    print(df["category"].value_counts())

    train, temporary = train_test_split(
        df,
        test_size=0.30,
        random_state=SEED,
        stratify=df["category"]
    )

    validation, test = train_test_split(
        temporary,
        test_size=0.50,
        random_state=SEED,
        stratify=temporary["category"]
    )

    assert not set(train["description"]).intersection(
        test["description"]
    )

    assert not set(train["description"]).intersection(
        validation["description"]
    )

    assert not set(validation["description"]).intersection(
        test["description"]
    )

    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=4000,
        min_df=2,
        sublinear_tf=True,
        dtype=np.float32
    )

    encoder = LabelEncoder()

    vectorizer.fit(train["description"])
    encoder.fit(train["category"])

    def transform(split):

        x = vectorizer.transform(
            split["description"]
        ).toarray().astype(np.float32)

        y = encoder.transform(
            split["category"]
        ).astype(np.int64)

        return x, y

    X_train, y_train = transform(train)
    X_val, y_val = transform(validation)
    X_test, y_test = transform(test)

    np.savez_compressed(
        DATA / "processed_dataset.npz",
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test
    )

    joblib.dump({
        "vectorizer": vectorizer,
        "label_encoder": encoder
    }, DATA / "preprocessor.joblib")

    df.to_csv(
        DATA / "cleaned_transactions.csv",
        index=False
    )

    for name, split in [
        ("train", train),
        ("validation", validation),
        ("test", test)
    ]:

        split.to_csv(
            DATA / f"{name}.csv",
            index=False
        )

    metadata = {
        "dataset": "US Bank Transaction Categories v2",
        "source": (
            "https://huggingface.co/datasets/"
            "DoDataThings/"
            "us-bank-transaction-categories-v2"
        ),
        "license": "MIT",
        "synthetic_data": True,
        "original_rows": original_rows,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "debit_rows": debit_rows,
        "ambiguous_rows_removed": ambiguous_rows,
        "cleaned_rows": len(df),
        "training_samples": len(train),
        "validation_samples": len(validation),
        "test_samples": len(test),
        "input_features": X_train.shape[1],
        "number_of_classes": len(encoder.classes_),
        "classes": encoder.classes_.tolist(),
        "feature_method": "Character-level TF-IDF",
        "ngram_range": [3, 5],
        "seed": SEED,
        "exact_description_overlap": False,
        "amount_available": False,
        "date_available": False
    }

    with open(
        RESULTS / "data_metadata.json", "w"
    ) as file:

        json.dump(metadata, file, indent=4)

    df["category"].value_counts().plot(
        kind="bar",
        figsize=(12, 6)
    )

    plt.title("Transaction Category Distribution")
    plt.ylabel("Number of Transactions")
    plt.xlabel("Category")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(
        RESULTS / "category_distribution.png",
        dpi=150
    )

    plt.close()

    plt.figure(figsize=(7, 5))

    plt.bar(
        ["Training", "Validation", "Test"],
        [len(train), len(validation), len(test)]
    )

    plt.ylabel("Number of Samples")
    plt.title("Dataset Split")
    plt.tight_layout()

    plt.savefig(
        RESULTS / "dataset_split.png",
        dpi=150
    )

    plt.close()

    print("\nDataset Metadata:")
    print(json.dumps(metadata, indent=4))

    print("\nTraining shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Test shape:", X_test.shape)

    print("\nV2 preprocessing completed successfully.")


if __name__ == "__main__":
    main()