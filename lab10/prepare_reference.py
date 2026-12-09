import json
from pathlib import Path

import torch
import numpy as np
from torchvision import datasets, transforms

OUT = Path("results/monitoring")
OUT.mkdir(parents=True, exist_ok=True)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

dataset = datasets.FashionMNIST(
    root="../lab08/data",
    train=True,
    download=False,
    transform=transform
)

generator = torch.Generator().manual_seed(42)

indices = torch.randperm(
    len(dataset), generator=generator
)[:1000].tolist()

values = [
    float(dataset[index][0].mean())
    for index in indices
]

reference = {
    "dataset": "Fashion-MNIST",
    "split": "train",
    "seed": 42,
    "samples": len(values),
    "feature": "normalized_mean_pixel_intensity",
    "mean": float(np.mean(values)),
    "std": float(np.std(values)),
    "values": values
}

(OUT / "reference_distribution.json").write_text(
    json.dumps(reference, indent=4)
)

print("Reference samples:", len(values))
print("Reference mean:", reference["mean"])
print("Reference std:", reference["std"])
print("Reference distribution saved successfully.")
