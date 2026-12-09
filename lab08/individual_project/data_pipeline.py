from pathlib import Path
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from datasets import load_from_disk

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "tty20"
RESULTS_DIR = BASE_DIR / "results"

SEED = 42
IMAGE_SIZE = 224
BATCH_SIZE = 32

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def get_transforms():
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            IMAGE_SIZE,
            scale=(0.8, 1.0)
        ),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.15
        ),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD)
    ])

    return train_transform, eval_transform


class HeritageDataset(Dataset):

    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        row = self.dataset[index]

        image = row["image"].convert("RGB")
        label = int(row["label"])

        image = self.transform(image)

        return image, label


def get_dataloaders(batch_size=BATCH_SIZE):

    dataset = load_from_disk(str(DATA_DIR))
    classes = dataset["train"].features["label"].names

    for split in ["validation", "test"]:
        assert dataset[split].features["label"].names == classes

    train_transform, eval_transform = get_transforms()

    train_dataset = HeritageDataset(
        dataset["train"],
        train_transform
    )

    val_dataset = HeritageDataset(
        dataset["validation"],
        eval_transform
    )

    test_dataset = HeritageDataset(
        dataset["test"],
        eval_transform
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, test_loader, classes


if __name__ == "__main__":

    torch.manual_seed(SEED)

    train_loader, val_loader, test_loader, classes = (
        get_dataloaders()
    )

    images, labels = next(iter(train_loader))

    assert images.shape[1:] == (3, 224, 224)
    assert torch.isfinite(images).all()
    assert labels.min().item() >= 0
    assert labels.max().item() < len(classes)

    config = {
        "dataset": "Türkiye Tarihi Yerler TTY-20",
        "dataset_path": "data/tty20",
        "number_of_classes": len(classes),
        "classes": classes,
        "image_size": IMAGE_SIZE,
        "image_mode": "RGB",
        "batch_size": BATCH_SIZE,
        "seed": SEED,
        "num_workers": 0,
        "normalization_mean": MEAN,
        "normalization_std": STD,
        "train_samples": len(train_loader.dataset),
        "validation_samples": len(val_loader.dataset),
        "test_samples": len(test_loader.dataset),
        "augmentation": {
            "random_resized_crop_scale": [0.8, 1.0],
            "horizontal_flip_probability": 0.5,
            "rotation_degrees": 10,
            "color_jitter": 0.15
        },
        "evaluation_transform": {
            "resize": 256,
            "center_crop": 224
        }
    }

    RESULTS_DIR.mkdir(exist_ok=True)

    (RESULTS_DIR / "preprocessing_config.json").write_text(
        json.dumps(config, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("Miras AI - Data Pipeline")
    print("Classes:", len(classes))
    print("Training samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Test samples:", len(test_loader.dataset))
    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Image values are finite:", torch.isfinite(images).all().item())
    print("MPS available:", torch.backends.mps.is_available())
    print("Data pipeline completed successfully.")
