import json
from pathlib import Path

import torch
from torchvision import datasets, transforms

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
)[:100].tolist()

payloads = []

for index in indices:
    image, label = dataset[index]
    payloads.append({
        "image": image.squeeze(0).tolist()
    })

Path("results/load_testing").mkdir(
    parents=True, exist_ok=True
)

Path("results/load_testing/payloads.json").write_text(
    json.dumps(payloads),
    encoding="utf-8"
)

print("100 real Fashion-MNIST payloads prepared successfully.")
