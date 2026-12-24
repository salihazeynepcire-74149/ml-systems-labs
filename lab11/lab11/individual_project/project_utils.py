from pathlib import Path
import sys
import torch
import numpy as np
import pandas as pd

from PIL import ImageFilter
from torchvision import transforms
from torchvision.transforms.functional import (
    to_pil_image,
    to_tensor
)
from torch.utils.data import Dataset, DataLoader
from datasets import load_from_disk

BASE_DIR = Path(__file__).resolve().parent
REPO_DIR = BASE_DIR.parents[1]
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

sys.path.insert(
    0,
    str(REPO_DIR / "lab10" / "individual_project")
)

from inference import load_model as load_baseline, MODEL_PATH

CLASSES = list(torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)["classes"])

CONFIG = {
    "evaluation_resize": 256,
    "image_size": 224,
    "mean": [0.485, 0.456, 0.406],
    "std": [0.229, 0.224, 0.225]
}

def load_model():
    model, classes = load_baseline()
    assert list(classes) == CLASSES
    return model


DATA_DIR = (
    REPO_DIR / "lab08" / "individual_project"
    / "data" / "tty20"
)

SEED = 42

torch.manual_seed(SEED)
torch.set_num_threads(4)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

CONDITIONS = {
    "Gaussian Noise": [0, 0.05, 0.1, 0.2],
    "Gaussian Blur": [0, 1, 2],
    "Brightness": [0.5, 0.75, 1, 1.25, 1.5]
}

RAW_TRANSFORM = transforms.Compose([
    transforms.Resize(CONFIG["evaluation_resize"]),
    transforms.CenterCrop(CONFIG["image_size"]),
    transforms.ToTensor()
])


class HeritageDataset(Dataset):
    def __init__(self, dataset, transform=RAW_TRANSFORM):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]

        image = self.transform(
            sample["image"].convert("RGB")
        )

        return image, int(sample["label"])


def get_loader(split, batch_size=32, transform=RAW_TRANSFORM):
    dataset = load_from_disk(str(DATA_DIR))

    assert (
        dataset["train"].features["label"].names
        == CLASSES
    )

    return DataLoader(
        HeritageDataset(dataset[split], transform),
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED)
    )


def normalize(images):
    mean = images.new_tensor(
        CONFIG["mean"]
    ).view(1, 3, 1, 1)

    std = images.new_tensor(
        CONFIG["std"]
    ).view(1, 3, 1, 1)

    return (images - mean) / std


def corrupt(images, kind, value, generator):
    if kind == "Gaussian Noise":
        if value == 0:
            return images

        noise = torch.randn(
            images.shape,
            generator=generator
        ) * value

        return (images + noise).clamp(0, 1)

    if kind == "Gaussian Blur":
        if value == 0:
            return images

        return torch.stack([
            to_tensor(
                to_pil_image(image).filter(
                    ImageFilter.GaussianBlur(radius=value)
                )
            )
            for image in images
        ])

    if kind == "Brightness":
        return (images * value).clamp(0, 1)

    raise ValueError(kind)


def evaluate(model, loader, model_name):
    model.eval()
    rows = []
    slices = []

    for kind, values in CONDITIONS.items():
        for value in values:
            generator = torch.Generator().manual_seed(SEED)

            confusion = np.zeros(
                (len(CLASSES), len(CLASSES)),
                dtype=int
            )

            top3_correct = 0

            with torch.inference_mode():
                for images, labels in loader:
                    images = corrupt(
                        images, kind, value, generator
                    )

                    logits = model(
                        normalize(images.to(DEVICE))
                    )

                    predictions = logits.argmax(1).cpu()

                    top3 = logits.topk(3, dim=1).indices.cpu()

                    top3_correct += (
                        top3 == labels[:, None]
                    ).any(dim=1).sum().item()

                    np.add.at(
                        confusion,
                        (labels.numpy(), predictions.numpy()),
                        1
                    )

            total = int(confusion.sum())
            correct = int(confusion.trace())
            accuracy = correct / total

            rows.append({
                "model": model_name,
                "corruption": kind,
                "severity": value,
                "samples": total,
                "accuracy": accuracy,
                "top3_accuracy": top3_correct / total
            })

            for index, name in enumerate(CLASSES):
                count = int(confusion[index].sum())
                correct_class = int(confusion[index, index])

                errors = confusion[index].copy()
                errors[index] = 0

                slices.append({
                    "model": model_name,
                    "corruption": kind,
                    "severity": value,
                    "class": name,
                    "samples": count,
                    "correct": correct_class,
                    "errors": count - correct_class,
                    "accuracy": correct_class / count if count else np.nan,
                    "most_confused_with": (
                        CLASSES[int(errors.argmax())]
                        if errors.sum() else ""
                    ),
                    "confusion_count": int(errors.max())
                })

            print(
                f"{model_name} | {kind:15s} | "
                f"Severity={value:.2f} | "
                f"Accuracy={accuracy*100:.2f}% | "
                f"Top3={top3_correct/total*100:.2f}%",
                flush=True
            )

    return pd.DataFrame(rows), pd.DataFrame(slices)
