import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def create_dataloaders(config):
    data_cfg = config["data"]
    seed = config["experiment"]["seed"]

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            (data_cfg["normalization_mean"],),
            (data_cfg["normalization_std"],)
        )
    ])

    full_train = datasets.FashionMNIST(
        root=data_cfg["root"],
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.FashionMNIST(
        root=data_cfg["root"],
        train=False,
        download=True,
        transform=transform
    )

    val_size = int(
        len(full_train) * data_cfg["validation_split"]
    )
    train_size = len(full_train) - val_size

    train_dataset, val_dataset = random_split(
        full_train,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed)
    )

    loader_options = {
        "batch_size": data_cfg["batch_size"],
        "num_workers": data_cfg["num_workers"],
        "pin_memory": data_cfg["pin_memory"]
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        **loader_options
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_options
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_options
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    import yaml

    with open("configs/baseline.yaml", "r") as f:
        config = yaml.safe_load(f)

    train, val, test = create_dataloaders(config)

    images, labels = next(iter(train))

    print("Dataset: Fashion-MNIST")
    print("Training samples:", len(train.dataset))
    print("Validation samples:", len(val.dataset))
    print("Test samples:", len(test.dataset))
    print("Batch shape:", images.shape)
    print("Labels shape:", labels.shape)
    print("Dataset preparation successful.")