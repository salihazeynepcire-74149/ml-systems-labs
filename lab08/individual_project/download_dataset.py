from pathlib import Path
from datasets import load_dataset, load_from_disk

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "tty20"

DATASET_ID = "KeremTT/turkiye-tarihi-yerler-tty20"

EXPECTED = {
    "train": 3328,
    "validation": 721,
    "test": 706
}

if DATA_DIR.exists():
    dataset = load_from_disk(str(DATA_DIR))
    print("Dataset already exists.")
else:
    dataset = load_dataset(DATASET_ID)

    for split, expected in EXPECTED.items():
        assert len(dataset[split]) == expected

    DATA_DIR.parent.mkdir(parents=True, exist_ok=True)
    dataset.save_to_disk(str(DATA_DIR))

for split, expected in EXPECTED.items():
    assert len(dataset[split]) == expected
    print(split, len(dataset[split]))

assert len(dataset["train"].features["label"].names) == 20

print("Dataset ready.")
