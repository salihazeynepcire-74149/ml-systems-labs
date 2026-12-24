from pathlib import Path
import sys
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

BASE_DIR = Path(__file__).resolve().parent
LAB10_DIR = BASE_DIR.parent / "lab10"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

sys.path.insert(0, str(LAB10_DIR))

from models import TeacherCNN

SEED = 42

torch.manual_seed(SEED)
torch.set_num_threads(4)


def load_model():
    checkpoint = torch.load(
        LAB10_DIR / "checkpoints/baseline_fp32.pt",
        map_location="cpu",
        weights_only=True
    )

    for key in ["model_state_dict", "state_dict"]:
        if key in checkpoint:
            checkpoint = checkpoint[key]
            break

    model = TeacherCNN()
    model.load_state_dict(checkpoint)
    return model.eval()


def normalize(images):
    return images * 2.0 - 1.0


def get_loader(train=False, batch_size=128):
    dataset = datasets.FashionMNIST(
        root=str(LAB10_DIR / "data"),
        train=train,
        download=True,
        transform=transforms.ToTensor()
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED)
    )
