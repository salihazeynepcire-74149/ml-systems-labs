from pathlib import Path
import json
import torch
from torch import nn
from torchvision.models import (
    mobilenet_v3_small,
    MobileNet_V3_Small_Weights
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"


def build_model(num_classes=20, pretrained=False):

    weights = (
        MobileNet_V3_Small_Weights.IMAGENET1K_V1
        if pretrained
        else None
    )

    model = mobilenet_v3_small(weights=weights)

    in_features = model.classifier[-1].in_features

    model.classifier[-1] = nn.Linear(
        in_features,
        num_classes
    )

    return model


def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
    )


def get_device():

    if torch.backends.mps.is_available():
        return torch.device("mps")

    if torch.cuda.is_available():
        return torch.device("cuda")

    return torch.device("cpu")


if __name__ == "__main__":

    torch.manual_seed(42)

    model = build_model(
        num_classes=20,
        pretrained=True
    )

    model.eval()

    sample = torch.randn(1, 3, 224, 224)

    with torch.inference_mode():
        output = model(sample)

    assert output.shape == (1, 20)
    assert torch.isfinite(output).all()

    parameters = count_parameters(model)

    trainable_parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    info = {
        "project": "Miras AI",
        "architecture": "MobileNetV3-Small",
        "pretrained_weights": "IMAGENET1K_V1",
        "number_of_classes": 20,
        "input_shape": [1, 3, 224, 224],
        "output_shape": list(output.shape),
        "total_parameters": parameters,
        "trainable_parameters": trainable_parameters,
        "precision": "FP32",
        "training_device": str(get_device()),
        "loss_function": "CrossEntropyLoss",
        "optimizer": "Adam",
        "planned_optimization": "INT8 quantization"
    }

    RESULTS_DIR.mkdir(exist_ok=True)

    (RESULTS_DIR / "model_info.json").write_text(
        json.dumps(info, indent=4),
        encoding="utf-8"
    )

    print("Miras AI - Model Architecture")
    print(json.dumps(info, indent=4))
    print("Model architecture test completed successfully.")
