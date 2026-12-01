# Data Card – AI-Based Personal Finance Assistant

## Student Information

- Student: Saliha Zeynep Cire
- Student ID: 74149
- Course: Machine Learning [CII5SE039CI]
- University: Vistula University

## 1. Dataset Overview

Two publicly available synthetic financial datasets
were evaluated during the baseline development stage.

The first dataset was used for the initial experiment.
The second dataset was selected to improve transaction
classification performance.

## 2. Dataset V1 – Personal Finance Data

### Source

- Author: Ramya Pintchy
- Platform: Kaggle
- License: MIT
- Data type: Synthetic
- File: Personal_Finance_Dataset.csv
- URL: https://www.kaggle.com/datasets/ramyapintchy/personal-finance-data

### Dataset Attributes

| Attribute | Description |
|---|---|
| Date | Transaction date |
| Transaction Description | Text description |
| Category | Transaction category |
| Amount | Transaction amount |
| Type | Income or expense |

### Data Quality

| Metric | Value |
|---|---:|
| Original records | 1,500 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Selected expense records | 1,222 |
| Classification categories | 8 |

### Preprocessing

- Missing-value inspection and duplicate removal.
- Date and amount conversion.
- Text normalization.
- Word-level TF-IDF with 1,000 features.
- Three numerical features.
- StandardScaler for numerical features.
- LabelEncoder for category labels.
- Stratified dataset splitting.

### Dataset Split

| Split | Samples |
|---|---:|
| Training | 855 |
| Validation | 183 |
| Test | 184 |

### Limitations

The initial dataset contains synthetic descriptions
that appear to provide insufficient information
for reliable category prediction.

The Salary category is incorrectly associated
with expense transactions.

The initial MLP achieved 13.59% test accuracy
and demonstrated severe overfitting.

This experiment is retained for transparency.

## 3. Dataset V2 – US Bank Transaction Categories v2

### Source

- Publisher: DoDataThings
- Platform: Hugging Face
- License: MIT
- Data type: Synthetic
- File: transactions-synthetic.csv
- URL: https://huggingface.co/datasets/DoDataThings/us-bank-transaction-categories-v2

### Dataset Attributes

| Attribute | Description |
|---|---|
| description | Bank transaction description |
| category | Transaction category label |

### Data Quality

| Metric | Value |
|---|---:|
| Original records | 68,000 |
| Missing values | 0 |
| Original duplicate rows | 22,298 |
| Debit transactions | 60,007 |
| Ambiguous rows removed | 37 |
| Final cleaned records | 36,119 |
| Classification categories | 16 |

### Category Distribution

| Category | Records |
|---|---:|
| Education | 1,477 |
| Entertainment | 1,839 |
| Fees | 1,181 |
| Groceries | 3,388 |
| Healthcare | 1,969 |
| Insurance | 2,885 |
| Mortgage | 1,375 |
| Personal Care | 2,044 |
| Rent | 1,605 |
| Restaurants | 3,472 |
| Shopping | 3,674 |
| Subscription | 1,971 |
| Transfer | 1,577 |
| Transportation | 2,778 |
| Travel | 2,019 |
| Utilities | 2,865 |
| Total | 36,119 |

## 4. V2 Preprocessing Pipeline

1. Load the original CSV dataset.
2. Inspect missing values and duplicate records.
3. Normalize transaction descriptions.
4. Select debit transactions.
5. Remove debit prefixes.
6. Remove descriptions with conflicting labels.
7. Remove duplicate normalized descriptions.
8. Filter categories with insufficient samples.
9. Perform stratified dataset splitting.
10. Fit the feature extractor on training data.
11. Transform the validation and test datasets.
12. Encode category labels.
13. Save processed datasets and preprocessing artifacts.

## 5. Feature Engineering

| Setting | Value |
|---|---|
| Feature extraction | Character-level TF-IDF |
| Analyzer | char_wb |
| Character n-grams | 3-5 |
| Maximum features | 4,000 |
| Minimum document frequency | 2 |
| Sublinear term frequency | Enabled |
| Feature precision | Float32 |
| Target encoding | LabelEncoder |

Character-level features help represent variations
in merchant names, abbreviations, and transaction
description formats.

## 6. V2 Dataset Split

| Split | Samples | Approximate Ratio |
|---|---:|---:|
| Training | 25,283 | 70% |
| Validation | 5,418 | 15% |
| Test | 5,418 | 15% |
| Total | 36,119 | 100% |

Random seed: 42.

Stratified splitting preserves the approximate
category distribution across dataset partitions.

## 7. Data Leakage Prevention

The following measures were implemented:

- Duplicate normalized descriptions were removed
  before dataset splitting.
- Descriptions with conflicting labels were removed.
- TF-IDF was fitted on training data only.
- LabelEncoder was fitted on training data only.
- Validation and test features were transformed
  using the fitted training feature extractor.
- Exact normalized description overlap between
  dataset partitions was checked using assertions.
- Model selection was based on validation loss.

Similar merchant names and generated transaction
templates may still appear across different splits.

Merchant-level independence has not been established.

## 8. Baseline Performance

| Metric | V1 | V2 |
|---|---:|---:|
| Test accuracy | 13.59% | 97.90% |
| Macro F1-score | 0.0447 | 0.9804 |
| Model size (MB) | 0.553 | 2.089 |
| Mean model latency (ms) | 0.0435 | 0.0880 |

V2 is selected as the baseline for further
individual project development.

The two experiments use different datasets and
category definitions. Their results should not
be interpreted as a controlled comparison.

## 9. Intended Use

The V2 dataset is intended for:

- Educational machine learning experiments.
- Debit transaction categorization.
- Lightweight MLP classification.
- Model compression and INT8 quantization research.
- Personal finance assistant prototype development.

## 10. Privacy and Ethical Considerations

Both datasets contain synthetic financial records.

No private bank account information was collected
for these experiments.

The trained model is an educational prototype
and should not be used as an authoritative
financial decision-making system.

Future applications using real financial records
must consider privacy, secure storage, and
appropriate data protection requirements.

## 11. Known Limitations

- Both datasets are synthetic.
- Real-world classification performance is unknown.
- V2 primarily represents US transaction formats.
- V2 does not include transaction amounts or dates.
- Transfer transactions are not necessarily expenses.
- Similar generated templates may occur across splits.
- Budget calculations require additional transaction data.
- The reported latency excludes text preprocessing.
- The model requires further independent evaluation.

## 12. Reproducibility

V1 preprocessing:

```bash
python individual_project/preprocessing.py
```

V2 preprocessing:

```bash
python individual_project/v2/preprocessing.py
```

V2 baseline training:

```bash
python individual_project/v2/train_baseline.py
```

All experiments use random seed 42.

## 13. Saved Artifacts

The preprocessing pipeline generates:

- cleaned_transactions.csv
- train.csv
- validation.csv
- test.csv
- processed_dataset.npz
- preprocessor.joblib
- data_metadata.json
- category_distribution.png
- dataset_split.png

The training pipeline generates model checkpoints,
evaluation metrics, training history, classification
reports, and confusion matrices.

## 14. Future Improvements

Future work should include:

- Merchant-independent dataset splitting.
- Evaluation using realistic external transactions.
- Integration of transaction dates and amounts.
- Separate handling of transfers and expenses.
- INT8 quantization of the FinanceMLP model.
- End-to-end inference benchmarking.
- Streamlit application development.