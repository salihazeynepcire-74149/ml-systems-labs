import math
from pathlib import Path

import torch
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from models import TeacherCNN


def quantize_tensor(weight, bits, per_channel=False):

    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax

    if per_channel:
        dimensions = tuple(range(1, weight.ndim))

        max_abs = weight.abs().amax(
            dim=dimensions,
            keepdim=True
        )

    else:
        max_abs = weight.abs().max()

    scale = (max_abs / qmax).clamp_min(1e-12)

    quantized = torch.round(
        weight / scale
    ).clamp(qmin, qmax).to(torch.int8)

    reconstructed = quantized.float() * scale

    return quantized, reconstructed, scale


def main():

    torch.manual_seed(42)
    torch.set_num_threads(4)

    output = Path("results/manual_quantization")
    output.mkdir(parents=True, exist_ok=True)

    model = TeacherCNN()

    model.load_state_dict(
        torch.load(
            "checkpoints/teacher_baseline.pt",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    weight = model.classifier[1].weight.detach()

    print("Selected tensor: classifier.1.weight")
    print("Tensor shape:", tuple(weight.shape))
    print("Number of weights:", weight.numel())
    print("Minimum:", weight.min().item())
    print("Maximum:", weight.max().item())

    results = []

    for bits in [8, 4, 2]:

        for per_channel in [False, True]:

            method = (
                "per_channel"
                if per_channel
                else "per_tensor"
            )

            quantized, reconstructed, scale = (
                quantize_tensor(
                    weight,
                    bits,
                    per_channel
                )
            )

            error = weight - reconstructed

            mse = error.square().mean().item()

            mae = error.abs().mean().item()

            max_error = error.abs().max().item()

            original_bytes = (
                weight.numel() * weight.element_size()
            )

            packed_bytes = math.ceil(
                weight.numel() * bits / 8
            )

            scale_bytes = scale.numel() * 4

            estimated_bytes = packed_bytes + scale_bytes

            results.append({
                "bits": bits,
                "method": method,
                "zero_point": 0,
                "scale_min": scale.min().item(),
                "scale_max": scale.max().item(),
                "mse": mse,
                "mae": mae,
                "max_absolute_error": max_error,
                "original_bytes": original_bytes,
                "estimated_packed_bytes": estimated_bytes,
                "estimated_compression_ratio": (
                    original_bytes / estimated_bytes
                )
            })

            name = f"{bits}bit_{method}"

            torch.save({
                "quantized": quantized,
                "scale": scale,
                "bits": bits,
                "zero_point": 0
            }, output / f"{name}.pt")

            print(f"\n{name}")
            print(f"MSE: {mse:.10f}")
            print(f"MAE: {mae:.10f}")
            print(f"Maximum error: {max_error:.10f}")

            plt.figure(figsize=(8, 5))

            plt.hist(
                weight.flatten().numpy(),
                bins=100,
                alpha=0.6,
                label="Original FP32"
            )

            plt.hist(
                reconstructed.flatten().numpy(),
                bins=100,
                alpha=0.6,
                label="Reconstructed"
            )

            plt.xlabel("Weight Value")
            plt.ylabel("Frequency")
            plt.title(f"{bits}-bit Quantization: {method}")
            plt.legend()
            plt.tight_layout()

            plt.savefig(
                output / f"{name}_distribution.png",
                dpi=150
            )

            plt.close()

            examples = pd.DataFrame({
                "original": weight.flatten()[:20].numpy(),
                "quantized": quantized.flatten()[:20].numpy(),
                "reconstructed": (
                    reconstructed.flatten()[:20].numpy()
                ),
                "absolute_error": (
                    error.abs().flatten()[:20].numpy()
                )
            })

            examples.to_csv(
                output / f"{name}_examples.csv",
                index=False
            )

    df = pd.DataFrame(results)

    df.to_csv(
        output / "quantization_comparison.csv",
        index=False
    )

    plt.figure(figsize=(8, 5))

    for method in ["per_tensor", "per_channel"]:

        subset = df[df["method"] == method]

        plt.plot(
            subset["bits"],
            subset["mse"],
            marker="o",
            label=method
        )

    plt.yscale("log")
    plt.xticks([2, 4, 8])
    plt.xlabel("Bit Width")
    plt.ylabel("Mean Squared Error")
    plt.title("Quantization Error Comparison")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        output / "mse_comparison.png",
        dpi=150
    )

    plt.close()

    print("\nFinal Quantization Results:")
    print(df.to_string(index=False))

    print("\nManual quantization completed successfully.")


if __name__ == "__main__":
    main()