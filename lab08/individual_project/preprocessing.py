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
from sklearn.preprocessing import StandardScaler, LabelEncoder


SEED = 42

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)


def numeric_features(df):

    dates = pd.to_datetime(df["Date"])

    return np.column_stack([
        np.log1p(df["Amount"].abs().to_numpy()),
        dates.dt.month.to_numpy(),
        dates.dt.dayofweek.to_numpy()
    ])


def main():

    df = pd.read_csv(
        DATA / "Personal_Finance_Dataset.csv"
    )

    df.columns = df.columns.str.strip()

    original_rows = len(df)
    missing_values = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    print("Original dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("Missing values:", missing_values)
    print("Duplicate rows:", duplicate_rows)

    required = [
        "Date",
        "Transaction Description",
        "Category",
        "Amount",
        "Type"
    ]

    df = df.dropna(subset=required).copy()

    df["Date"] = pd.to_datetime(
        df["Date"],
        errors="coerce"
    )

    df["Amount"] = pd.to_numeric(
        df["Amount"],
        errors="coerce"
    )

    df = df.dropna(subset=required)

    df["Transaction Description"] = (
        df["Transaction Description"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df["Category"] = (
        df["Category"].astype(str).str.strip()
    )

    df["Type"] = (
        df["Type"].astype(str).str.strip()
    )

    df = df.drop_duplicates().reset_index(drop=True)

    df.to_csv(
        DATA / "cleaned_transactions.csv",
        index=False
    )

    expenses = df[
        df["Type"].str.lower() == "expense"
    ].copy().reset_index(drop=True)

    if expenses.empty:
        raise ValueError("No expense records found.")

    print("\nExpense category distribution:")
    print(expenses["Category"].value_counts())

    train, temporary = train_test_split(
        expenses,
        test_size=0.30,
        random_state=SEED,
        stratify=expenses["Category"]
    )

    validation, test = train_test_split(
        temporary,
        test_size=0.50,
        random_state=SEED,
        stratify=temporary["Category"]
    )

    vectorizer = TfidfVectorizer(
        max_features=1000,
        ngram_range=(1, 2),
        sublinear_tf=True
    )

    scaler = StandardScaler()
    encoder = LabelEncoder()

    vectorizer.fit(train["Transaction Description"])
    scaler.fit(numeric_features(train))
    encoder.fit(train["Category"])

    def transform(split):

        text_features = vectorizer.transform(
            split["Transaction Description"]
        ).toarray()

        numbers = scaler.transform(
            numeric_features(split)
        )

        x = np.concatenate(
            [text_features, numbers],
            axis=1
        ).astype(np.float32)

        y = encoder.transform(
            split["Category"]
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
        "scaler": scaler,
        "label_encoder": encoder
    }, DATA / "preprocessor.joblib")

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
        "dataset": "Personal Finance Data",
        "source": (
            "https://www.kaggle.com/datasets/"
            "ramyapintchy/personal-finance-data"
        ),
        "license": "MIT",
        "synthetic_data": True,
        "original_rows": original_rows,
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "cleaned_rows": len(df),
        "expense_rows": len(expenses),
        "training_samples": len(train),
        "validation_samples": len(validation),
        "test_samples": len(test),
        "input_features": X_train.shape[1],
        "number_of_classes": len(encoder.classes_),
        "classes": encoder.classes_.tolist(),
        "seed": SEED
    }

    with open(
        RESULTS / "data_metadata.json", "w"
    ) as file:
        json.dump(metadata, file, indent=4)

    expenses["Category"].value_counts().plot(
        kind="bar",
        figsize=(10, 5)
    )

    plt.title("Expense Category Distribution")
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

    print("\nData preprocessing completed successfully.")


if __name__ == "__main__":
    main()