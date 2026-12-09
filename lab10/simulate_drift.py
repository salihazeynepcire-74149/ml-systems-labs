import json
from pathlib import Path

import requests
import torch
import numpy as np
from torchvision import datasets, transforms

from drift_detection import detect_drift

URL = "http://127.0.0.1:8000"
OUT = Path("results/monitoring")
LOG = Path("logs/requests.jsonl")

OUT.mkdir(parents=True, exist_ok=True)

reference = json.loads(
    (OUT / "reference_distribution.json").read_text()
)["values"]

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = datasets.FashionMNIST(
    root="../lab08/data",
    train=False,
    download=False,
    transform=transform
)

generator = torch.Generator().manual_seed(42)

indices = torch.randperm(
    len(dataset), generator=generator
)[:200].tolist()

session = requests.Session()

health = session.get(URL + "/health", timeout=10)
health.raise_for_status()
assert health.json()["student_id"] == 74149


def run_scenario(name, brightness_shift):
    correct = 0

    with LOG.open("rb") as file:
        file.seek(0, 2)
        start_offset = file.tell()

    for index in indices:
        image, label = dataset[index]

        image = torch.clamp(
            image + brightness_shift, -1, 1
        )

        response = session.post(
            URL + "/predict",
            json={"image": image.squeeze(0).tolist()},
            timeout=10
        )

        response.raise_for_status()

        result = response.json()

        correct += int(
            result["predicted_class"] == label
        )

    with LOG.open("rb") as file:
        file.seek(start_offset)
        records = [
            json.loads(line)
            for line in file
        ]

    records = [
        record for record in records
        if record["endpoint"] == "/predict"
        and record["status_code"] == 200
        and record["input_mean"] is not None
    ]

    assert len(records) == len(indices)

    means = [record["input_mean"] for record in records]

    confidences = [
        record["confidence"] for record in records
    ]

    result = detect_drift(reference, means)

    result.update({
        "scenario": name,
        "brightness_shift": brightness_shift,
        "accuracy": correct / len(indices),
        "mean_confidence": float(np.mean(confidences))
    })

    (OUT / f"{name}_requests.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records)
    )

    print(json.dumps(result, indent=4))

    return result


results = [
    run_scenario("normal", 0.0),
    run_scenario("brightness_shift", 0.8)
]

(OUT / "drift_results.json").write_text(
    json.dumps(results, indent=4)
)

print("\nDrift simulation completed successfully.")
