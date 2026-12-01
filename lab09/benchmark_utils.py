import random
import time
import platform
import json
from pathlib import Path

import numpy as np
import torch
import psutil
import onnxruntime as ort

from models import TeacherCNN
from dataset import get_dataloaders


SEED = 42
WARMUP = 10
REPETITIONS = 100
ROUNDS = 5
DEFAULT_THREADS = 4

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
CHECKPOINTS = ROOT / "checkpoints"

RESULTS.mkdir(exist_ok=True)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_model():
    model = TeacherCNN()

    state_dict = torch.load(
        CHECKPOINTS / "teacher_baseline.pt",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


def get_sample():
    _, test_loader = get_dataloaders(
        batch_size=64,
        num_workers=0,
        seed=SEED
    )

    index = np.random.default_rng(SEED).integers(
        len(test_loader.dataset)
    )

    image, label = test_loader.dataset[int(index)]

    return image.unsqueeze(0), int(label), int(index)


@torch.inference_mode()
def measure_latency(
    function,
    warmup=WARMUP,
    repetitions=REPETITIONS
):
    for _ in range(warmup):
        function()

    timings = []

    for _ in range(repetitions):
        start = time.perf_counter_ns()
        function()
        end = time.perf_counter_ns()

        timings.append((end - start) / 1e6)

    return np.array(timings)


def summarize(timings, batch_size=1):
    timings = np.asarray(timings)

    mean = float(np.mean(timings))

    return {
        "mean_ms": mean,
        "p50_ms": float(np.percentile(timings, 50)),
        "p95_ms": float(np.percentile(timings, 95)),
        "p99_ms": float(np.percentile(timings, 99)),
        "std_ms": float(np.std(timings)),
        "min_ms": float(np.min(timings)),
        "max_ms": float(np.max(timings)),
        "throughput_samples_per_second": (
            batch_size * 1000 / mean
        ),
        "measurements": len(timings)
    }


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w") as file:
        json.dump(data, file, indent=4)


def get_system_info():
    battery = psutil.sensors_battery()

    return {
        "platform": platform.platform(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "onnxruntime_version": ort.__version__,
        "logical_cpu_cores": psutil.cpu_count(),
        "physical_cpu_cores": psutil.cpu_count(logical=False),
        "memory_gib": psutil.virtual_memory().total / 1024**3,
        "power_connected": (
            battery.power_plugged if battery else None
        ),
        "device": "CPU",
        "precision": "FP32",
        "seed": SEED,
        "warmup_iterations": WARMUP,
        "measured_iterations": REPETITIONS,
        "rounds": ROUNDS,
        "default_threads": DEFAULT_THREADS
    }


def main():
    set_seed()

    torch.set_num_threads(DEFAULT_THREADS)

    model = load_model()
    sample, label, index = get_sample()

    with torch.inference_mode():
        output = model(sample)

    system_info = get_system_info()

    system_info.update({
        "model": "TeacherCNN",
        "parameters": sum(
            p.numel() for p in model.parameters()
        ),
        "sample_index": index,
        "sample_label": label,
        "input_shape": list(sample.shape),
        "output_shape": list(output.shape)
    })

    save_json(
        system_info,
        RESULTS / "protocol" / "system_info.json"
    )

    print(json.dumps(system_info, indent=4))

    print("\nBenchmark utilities verified successfully.")


if __name__ == "__main__":
    main()