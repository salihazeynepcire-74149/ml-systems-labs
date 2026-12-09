import argparse
import json
import random
import time
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn as nn
import yaml
import mlflow
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from model import SalihaCNN
from dataset import create_dataloaders


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def load_config(path):
    with open(path, "r") as file:
        return yaml.safe_load(file)


def build_optimizer(model, config):
    name = config["optimizer"].lower()
    lr = config["learning_rate"]
    wd = config.get("weight_decay", 0.0)

    if name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=lr,
            weight_decay=wd
        )

    if name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=wd
        )

    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=wd
        )

    raise ValueError(f"Unsupported optimizer: {name}")


def build_scheduler(optimizer, config):
    name = config.get("scheduler", "none").lower()

    if name == "none":
        return None

    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=config.get("step_size", 2),
            gamma=config.get("gamma", 0.5)
        )

    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config["epochs"]
        )

    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=2
        )

    raise ValueError(f"Unsupported scheduler: {name}")


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    accumulation_steps=1
):
    model.train()
    optimizer.zero_grad()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    group_samples = 0

    start = time.perf_counter()

    for batch_index, (images, labels) in enumerate(loader):
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        batch_samples = labels.size(0)

        (loss * batch_samples).backward()
        group_samples += batch_samples

        should_update = (
            (batch_index + 1) % accumulation_steps == 0
            or batch_index + 1 == len(loader)
        )

        if should_update:
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(group_samples)

            optimizer.step()
            optimizer.zero_grad()
            group_samples = 0

        total_loss += loss.item() * batch_samples
        total_correct += (
            outputs.argmax(dim=1) == labels
        ).sum().item()
        total_samples += batch_samples

    duration = time.perf_counter() - start

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
        "duration_seconds": duration,
        "throughput": total_samples / duration
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)
        loss = criterion(outputs, labels)

        total_loss += loss.item() * labels.size(0)
        total_correct += (
            outputs.argmax(dim=1) == labels
        ).sum().item()
        total_samples += labels.size(0)

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples
    }


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    best_accuracy,
    best_state,
    history,
    config,
    train_loader
):
    path.parent.mkdir(parents=True, exist_ok=True)

    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": (
            scheduler.state_dict()
            if scheduler is not None else None
        ),
        "best_accuracy": best_accuracy,
        "best_model_state_dict": best_state,
        "history": history,
        "config": config,
        "torch_rng_state": torch.get_rng_state(),
        "python_rng_state": random.getstate(),
        "numpy_rng_state": np.random.get_state(),
        "loader_rng_state": train_loader.generator.get_state()
    }, path)


def create_plots(history, output_dir):
    df = pd.DataFrame(history)

    df.to_csv(
        output_dir / "training_history.csv",
        index=False
    )

    plt.figure(figsize=(8, 5))
    plt.plot(
        df["epoch"],
        df["train_loss"],
        marker="o",
        label="Training"
    )
    plt.plot(
        df["epoch"],
        df["val_loss"],
        marker="o",
        label="Validation"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        output_dir / "loss_curve.png",
        dpi=160
    )
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        df["epoch"],
        df["train_accuracy"],
        marker="o",
        label="Training"
    )
    plt.plot(
        df["epoch"],
        df["val_accuracy"],
        marker="o",
        label="Validation"
    )
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Training and Validation Accuracy")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(
        output_dir / "accuracy_curve.png",
        dpi=160
    )
    plt.close()


def flatten_config(config, prefix=""):
    result = {}

    for key, value in config.items():
        name = f"{prefix}.{key}" if prefix else key

        if isinstance(value, dict):
            result.update(flatten_config(value, name))
        else:
            result[name] = str(value)

    return result


def run_training(config_path):
    config = load_config(config_path)

    exp_cfg = config["experiment"]
    train_cfg = config["training"]
    model_cfg = config["model"]
    checkpoint_cfg = config["checkpoint"]
    mlflow_cfg = config["mlflow"]

    set_seed(exp_cfg["seed"])

    torch.set_num_threads(
        train_cfg.get("cpu_threads", 4)
    )

    device = torch.device(exp_cfg["device"])

    output_dir = (
        Path(config["output"]["directory"])
        / exp_cfg["name"]
    )

    checkpoint_dir = (
        Path(checkpoint_cfg["directory"])
        / exp_cfg["name"]
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    with open(output_dir / "config.yaml", "w") as file:
        yaml.safe_dump(config, file, sort_keys=False)

    train_loader, val_loader, test_loader = (
        create_dataloaders(config)
    )

    model = SalihaCNN(
        in_channels=model_cfg["in_channels"],
        num_classes=model_cfg["num_classes"]
    ).to(device)

    optimizer = build_optimizer(model, train_cfg)
    scheduler = build_scheduler(optimizer, train_cfg)
    criterion = nn.CrossEntropyLoss()

    start_epoch = 1
    best_accuracy = -1.0
    best_state = None
    history = []

    accumulation_steps = train_cfg.get(
        "gradient_accumulation_steps", 1
    )

    if accumulation_steps < 1:
        raise ValueError(
            "gradient_accumulation_steps must be positive"
        )

    resume_path = checkpoint_cfg.get("resume")

    if resume_path:
        # Only load trusted, locally generated checkpoints.
        checkpoint = torch.load(
            resume_path,
            map_location=device,
            weights_only=False
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        if (
            scheduler is not None
            and checkpoint["scheduler_state_dict"] is not None
        ):
            scheduler.load_state_dict(
                checkpoint["scheduler_state_dict"]
            )

        start_epoch = checkpoint["epoch"] + 1
        best_accuracy = checkpoint["best_accuracy"]
        best_state = checkpoint["best_model_state_dict"]
        history = checkpoint["history"]

        torch.set_rng_state(
            checkpoint["torch_rng_state"].cpu()
        )
        random.setstate(
            checkpoint["python_rng_state"]
        )
        np.random.set_state(
            checkpoint["numpy_rng_state"]
        )
        train_loader.generator.set_state(
            checkpoint["loader_rng_state"].cpu()
        )

        print(f"Resuming from epoch {start_epoch}")

    if start_epoch > train_cfg["epochs"]:
        raise ValueError(
            "Checkpoint already reached the configured epoch count."
        )

    parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Starting training pipeline...")
    print("Experiment:", exp_cfg["name"])
    print("Device:", device)
    print("Model parameters:", parameters)
    print("Batch size:", config["data"]["batch_size"])
    print("Optimizer:", train_cfg["optimizer"])
    print("Scheduler:", train_cfg["scheduler"])
    print("Epochs:", train_cfg["epochs"])
    print("Gradient accumulation:", accumulation_steps)

    if mlflow_cfg["enabled"]:
        mlflow.set_tracking_uri(
            mlflow_cfg["tracking_uri"]
        )
        mlflow.set_experiment(
            mlflow_cfg["experiment_name"]
        )

        run_context = mlflow.start_run(
            run_name=exp_cfg["name"]
        )
    else:
        run_context = nullcontext()

    start_time = time.perf_counter()

    with run_context:

        if mlflow_cfg["enabled"]:
            mlflow.log_params(flatten_config(config))
            mlflow.log_param(
                "model_parameters",
                parameters
            )

        for epoch in range(
            start_epoch,
            train_cfg["epochs"] + 1
        ):
            current_lr = optimizer.param_groups[0]["lr"]

            train_metrics = train_one_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                accumulation_steps
            )

            val_metrics = evaluate(
                model,
                val_loader,
                criterion,
                device
            )

            row = {
                "epoch": epoch,
                "train_loss": train_metrics["loss"],
                "train_accuracy": train_metrics["accuracy"],
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "duration_seconds": train_metrics[
                    "duration_seconds"
                ],
                "throughput": train_metrics["throughput"],
                "learning_rate": current_lr
            }

            history.append(row)

            print(
                f"Epoch {epoch}/{train_cfg['epochs']} | "
                f"Train Loss: {row['train_loss']:.4f} | "
                f"Train Acc: {row['train_accuracy']:.4f} | "
                f"Val Loss: {row['val_loss']:.4f} | "
                f"Val Acc: {row['val_accuracy']:.4f} | "
                f"Time: {row['duration_seconds']:.2f}s"
            )

            if mlflow_cfg["enabled"]:
                mlflow.log_metrics(
                    {
                        k: v for k, v in row.items()
                        if k != "epoch"
                    },
                    step=epoch
                )

            if row["val_accuracy"] > best_accuracy:
                best_accuracy = row["val_accuracy"]

                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value
                    in model.state_dict().items()
                }

                torch.save(
                    best_state,
                    checkpoint_dir / "best_model.pt"
                )

            if scheduler is not None:
                if isinstance(
                    scheduler,
                    torch.optim.lr_scheduler.ReduceLROnPlateau
                ):
                    scheduler.step(val_metrics["loss"])
                else:
                    scheduler.step()

            save_checkpoint(
                checkpoint_dir / "latest_checkpoint.pt",
                model,
                optimizer,
                scheduler,
                epoch,
                best_accuracy,
                best_state,
                history,
                config,
                train_loader
            )

            if checkpoint_cfg["save_every_epoch"]:
                save_checkpoint(
                    checkpoint_dir / f"epoch_{epoch}.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    best_accuracy,
                    best_state,
                    history,
                    config,
                    train_loader
                )

        training_duration = (
            time.perf_counter() - start_time
        )

        model.load_state_dict(best_state)

        torch.save(
            best_state,
            checkpoint_dir / "best_model.pt"
        )

        test_metrics = evaluate(
            model,
            test_loader,
            criterion,
            device
        )

        summary = {
            "experiment": exp_cfg["name"],
            "model": model_cfg["name"],
            "seed": exp_cfg["seed"],
            "device": str(device),
            "parameters": parameters,
            "epochs": train_cfg["epochs"],
            "batch_size": config["data"]["batch_size"],
            "optimizer": train_cfg["optimizer"],
            "scheduler": train_cfg["scheduler"],
            "learning_rate": train_cfg["learning_rate"],
            "gradient_accumulation_steps": accumulation_steps,
            "best_validation_accuracy": best_accuracy,
            "test_accuracy": test_metrics["accuracy"],
            "test_loss": test_metrics["loss"],
            "training_duration_seconds": training_duration,
            "model_size_bytes": (
                checkpoint_dir / "best_model.pt"
            ).stat().st_size
        }

        with open(output_dir / "metrics.json", "w") as file:
            json.dump(summary, file, indent=4)

        create_plots(history, output_dir)

        if mlflow_cfg["enabled"]:
            mlflow.log_metrics({
                "best_validation_accuracy": best_accuracy,
                "test_accuracy": test_metrics["accuracy"],
                "test_loss": test_metrics["loss"],
                "training_duration_seconds": training_duration,
                "model_size_bytes": summary[
                    "model_size_bytes"
                ]
            })

            mlflow.log_artifacts(
                str(output_dir),
                artifact_path="results"
            )

            mlflow.log_artifact(
                str(checkpoint_dir / "best_model.pt"),
                artifact_path="model"
            )

    print("\nFinal Results:")
    print(json.dumps(summary, indent=4))
    print("\nTraining pipeline completed successfully.")

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="configs/baseline.yaml"
    )

    args = parser.parse_args()
    run_training(args.config)