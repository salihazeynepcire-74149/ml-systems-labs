import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from app import load_model

BASE_DIR = Path(__file__).resolve().parents[1]

BASELINE_ACCURACY = 0.923
MINIMUM_ACCURACY = 0.903
SAMPLE_COUNT = 1000
SEED = 42


def test_accuracy_regression():
    torch.set_num_threads(4)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    data_dir = BASE_DIR.parent / "lab08" / "data"

    if not (data_dir / "FashionMNIST").exists():
        data_dir = BASE_DIR / "data"

    dataset = datasets.FashionMNIST(
        root=str(data_dir),
        train=False,
        download=True,
        transform=transform
    )

    generator = torch.Generator().manual_seed(SEED)

    indices = torch.randperm(
        len(dataset),
        generator=generator
    )[:SAMPLE_COUNT].tolist()

    subset = Subset(dataset, indices)

    loader = DataLoader(
        subset,
        batch_size=64,
        shuffle=False,
        num_workers=0
    )

    model = load_model()

    correct = 0
    total = 0

    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total

    result = {
        "student_id": 74149,
        "model": "TeacherCNN FP32",
        "dataset": "Fashion-MNIST",
        "seed": SEED,
        "test_samples": total,
        "correct_predictions": correct,
        "incorrect_predictions": total - correct,
        "lab08_accuracy": BASELINE_ACCURACY,
        "minimum_accuracy": MINIMUM_ACCURACY,
        "lab10_accuracy": accuracy,
        "accuracy_difference_percentage_points":
            (accuracy - BASELINE_ACCURACY) * 100,
        "status": "PASSED" if accuracy >= MINIMUM_ACCURACY else "FAILED"
    }

    (BASE_DIR / "results").mkdir(exist_ok=True)

    (BASE_DIR / "results" / "regression_results.json").write_text(
        json.dumps(result, indent=4),
        encoding="utf-8"
    )

    print("\n" + json.dumps(result, indent=4))

    assert total == SAMPLE_COUNT
    assert accuracy >= MINIMUM_ACCURACY
