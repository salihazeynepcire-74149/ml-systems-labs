import torch
import json
import hashlib
from pathlib import Path
from models import TeacherCNN

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "checkpoints" / "baseline_fp32.pt"

torch.set_num_threads(4)
torch.manual_seed(42)

checkpoint = torch.load(
    MODEL_PATH,
    map_location="cpu",
    weights_only=True
)

model = TeacherCNN()

if "model_state_dict" in checkpoint:
    state_dict = checkpoint["model_state_dict"]
elif "state_dict" in checkpoint:
    state_dict = checkpoint["state_dict"]
else:
    state_dict = checkpoint

model.load_state_dict(state_dict, strict=True)
model.eval()

sample = torch.rand(1, 1, 28, 28) * 2 - 1

with torch.inference_mode():
    output = model(sample)
    probabilities = torch.softmax(output, dim=1)

assert output.shape == (1, 10)
assert torch.isfinite(output).all()
assert torch.allclose(
    probabilities.sum(dim=1),
    torch.ones(1),
    atol=1e-6
)

result = {
    "student": "Saliha Zeynep Cire",
    "student_id": 74149,
    "architecture": "TeacherCNN",
    "dataset": "Fashion-MNIST",
    "precision": "FP32",
    "device": "CPU",
    "cpu_threads": 4,
    "parameters": sum(p.numel() for p in model.parameters()),
    "model_size_bytes": MODEL_PATH.stat().st_size,
    "sha256": hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(),
    "input_shape": list(sample.shape),
    "input_dtype": str(sample.dtype),
    "input_range": [-1, 1],
    "normalization_mean": 0.5,
    "normalization_std": 0.5,
    "output_shape": list(output.shape),
    "number_of_classes": 10,
    "probabilities_sum": probabilities.sum().item(),
    "lab08_accuracy": 0.923,
    "minimum_regression_accuracy": 0.903,
    "verification": "PASSED"
}

(BASE_DIR / "results").mkdir(exist_ok=True)

(BASE_DIR / "results" / "model_verification.json").write_text(
    json.dumps(result, indent=4),
    encoding="utf-8"
)

print(json.dumps(result, indent=4))
print("\nModel verification completed successfully.")
