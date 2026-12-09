import json
import hashlib
from pathlib import Path
from time import perf_counter

import torch
from PIL import Image
from torchvision import transforms

from heritage_model import build_model

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "checkpoints/heritage_baseline.pt"

torch.set_num_threads(4)

TRANSFORM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )
])


def load_model():
    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=True
    )

    classes = checkpoint["classes"]

    assert len(classes) == 20
    assert len(set(classes)) == 20

    model = build_model(
        num_classes=len(classes),
        pretrained=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    return model, classes


def predict_image(model, classes, image):
    tensor = TRANSFORM(
        image.convert("RGB")
    ).unsqueeze(0)

    start = perf_counter()

    with torch.inference_mode():
        output = model(tensor)
        probabilities = torch.softmax(output, dim=1)[0]
        scores, indices = probabilities.topk(3)

    latency_ms = (perf_counter() - start) * 1000

    top3 = [
        {
            "class_id": int(index),
            "class_name": classes[int(index)],
            "confidence": float(score)
        }
        for score, index in zip(scores, indices)
    ]

    return {
        "predicted_class": top3[0]["class_id"],
        "class_name": top3[0]["class_name"],
        "confidence": top3[0]["confidence"],
        "top3": top3,
        "probabilities": probabilities.tolist(),
        "latency_ms": latency_ms
    }


def model_info(model, classes):
    metrics = json.loads(
        (BASE_DIR / "baseline_metrics.json").read_text(
            encoding="utf-8"
        )
    )

    return {
        "project": "Miras AI",
        "student_id": 74149,
        "architecture": "MobileNetV3-Small",
        "dataset": "TTY-20",
        "device": "CPU",
        "precision": "FP32",
        "number_of_classes": len(classes),
        "parameters": sum(
            p.numel() for p in model.parameters()
        ),
        "model_size_mb": MODEL_PATH.stat().st_size / 1e6,
        "sha256": hashlib.sha256(
            MODEL_PATH.read_bytes()
        ).hexdigest(),
        "input_shape": [1, 3, 224, 224],
        "baseline_test_accuracy": metrics["test_accuracy"],
        "baseline_top3_accuracy": metrics["test_top3_accuracy"],
        "baseline_macro_f1": metrics["test_macro_f1"]
    }


if __name__ == "__main__":
    model, classes = load_model()

    image = Image.new("RGB", (256, 256), "white")
    result = predict_image(model, classes, image)

    assert len(result["probabilities"]) == 20
    assert len(result["top3"]) == 3
    assert abs(sum(result["probabilities"]) - 1) < 1e-5

    info = model_info(model, classes)

    info["verification"] = "PASSED"

    Path("results").mkdir(exist_ok=True)

    Path("results/model_verification.json").write_text(
        json.dumps(info, indent=4),
        encoding="utf-8"
    )

    print(json.dumps(info, indent=4))
    print("\nMiras AI model verification PASSED.")
