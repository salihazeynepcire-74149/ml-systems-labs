from pathlib import Path
from collections import Counter, defaultdict
from datasets import load_from_disk
from tqdm import tqdm
import hashlib
import json
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "tty20"
RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)

dataset = load_from_disk(str(DATA_DIR))
classes = dataset["train"].features["label"].names

hashes = defaultdict(list)
invalid_images = []
distribution = []
valid_counts = {}
split_sizes = {}

print("Dataset Validation - Miras AI")
print("Number of classes:", len(classes))
print("Classes:", classes)

for split in ["train", "validation", "test"]:
    counts = Counter()
    split_sizes[split] = len(dataset[split])

    assert dataset[split].features["label"].names == classes

    for index in tqdm(
        range(len(dataset[split])),
        desc=f"Validating {split}"
    ):
        try:
            row = dataset[split][index]
            label = row["label"]

            if not isinstance(label, int):
                raise ValueError("Invalid label type")

            if not 0 <= label < len(classes):
                raise ValueError("Invalid label")

            image = row["image"].convert("RGB")
            image.load()

            if image.width <= 0 or image.height <= 0:
                raise ValueError("Invalid dimensions")

            digest = hashlib.sha256()
            digest.update(
                f"{image.width}x{image.height}:".encode()
            )
            digest.update(image.tobytes())

            image_hash = digest.hexdigest()

            hashes[image_hash].append({
                "split": split,
                "index": index,
                "label": label,
                "class": classes[label]
            })

            counts[label] += 1

        except Exception as error:
            invalid_images.append({
                "split": split,
                "index": index,
                "error": str(error)
            })

    valid_counts[split] = sum(counts.values())

    for label, name in enumerate(classes):
        distribution.append({
            "split": split,
            "class": name,
            "count": counts[label]
        })

duplicates = [
    {"hash": key, "samples": items}
    for key, items in hashes.items()
    if len(items) > 1
]

cross_split = [
    group for group in duplicates
    if len({
        item["split"]
        for item in group["samples"]
    }) > 1
]

conflicting = [
    group for group in duplicates
    if len({
        item["label"]
        for item in group["samples"]
    }) > 1
]

report = {
    "dataset": "Türkiye Tarihi Yerler TTY-20",
    "number_of_classes": len(classes),
    "classes": classes,
    "total_images": sum(split_sizes.values()),
    "split_sizes": split_sizes,
    "valid_images": sum(valid_counts.values()),
    "valid_counts": valid_counts,
    "invalid_images": len(invalid_images),
    "unique_images": len(hashes),
    "duplicate_groups": len(duplicates),
    "cross_split_duplicate_groups": len(cross_split),
    "conflicting_label_groups": len(conflicting)
}

pd.DataFrame(distribution).to_csv(
    RESULTS_DIR / "class_distribution.csv",
    index=False
)

outputs = {
    "data_validation.json": report,
    "duplicate_details.json": duplicates,
    "invalid_images.json": invalid_images
}

for filename, content in outputs.items():
    (RESULTS_DIR / filename).write_text(
        json.dumps(
            content,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

print("\nVALIDATION RESULTS")
print(json.dumps(report, indent=4, ensure_ascii=False))
print("\nValidation completed successfully.")
