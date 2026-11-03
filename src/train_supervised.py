import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import accuracy_score, f1_score

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from stgcn import STGCN


def evaluate(model, loader, device):
    """
    Evaluate the model on validation data.
    """

    model.eval()

    y_true = []
    y_pred = []

    total_loss = 0
    total_samples = 0

    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():

        for X, y in loader:

            X = X.to(device)
            y = y.to(device)

            outputs = model(X)

            loss = criterion(outputs, y)

            total_loss += loss.item() * len(y)
            total_samples += len(y)

            predictions = outputs.argmax(dim=1)

            y_true.extend(y.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())

    return {
        "loss": total_loss / total_samples,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true,
            y_pred,
            labels=list(range(27)),
            average="macro",
            zero_division=0
        )
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=30
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=32
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.001
    )

    args = parser.parse_args()

    # Set random seeds
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    # Select GPU if available
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Training device:", device)

    # Load processed data
    data = np.load("data/processed/utd_mhad.npz")

    X_train = torch.tensor(
        data["X_train"],
        dtype=torch.float32
    )

    y_train = torch.tensor(
        data["y_train"],
        dtype=torch.long
    )

    X_val = torch.tensor(
        data["X_val"],
        dtype=torch.float32
    )

    y_val = torch.tensor(
        data["y_val"],
        dtype=torch.long
    )

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    # Initialize ST-GCN
    model = STGCN(num_classes=27).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr
    )

    # Create results directory
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    history = []
    best_accuracy = -1.0
    best_epoch = 0

    print("\nStarting ST-GCN training...\n")

    # Training loop
    for epoch in range(1, args.epochs + 1):

        model.train()

        running_loss = 0.0
        total_samples = 0

        for X, y in train_loader:

            X = X.to(device)
            y = y.to(device)

            optimizer.zero_grad()

            outputs = model(X)

            loss = criterion(outputs, y)

            loss.backward()

            optimizer.step()

            running_loss += loss.item() * len(y)
            total_samples += len(y)

        train_loss = running_loss / total_samples

        # Validation
        val_metrics = evaluate(
            model,
            val_loader,
            device
        )

        val_accuracy = val_metrics["accuracy"]
        val_f1 = val_metrics["macro_f1"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_accuracy,
            "val_macro_f1": val_f1
        })

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"Loss: {train_loss:.4f} | "
            f"Val Accuracy: {val_accuracy:.4f} | "
            f"Macro-F1: {val_f1:.4f}",
            flush=True
        )

        # Save best model
        if val_accuracy > best_accuracy:

            best_accuracy = val_accuracy
            best_epoch = epoch

            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "val_accuracy": val_accuracy,
                "val_macro_f1": val_f1
            }, results_dir / "best_stgcn.pt")

    # Save training history
    with open(
        results_dir / "history.csv",
        "w",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )

        writer.writeheader()
        writer.writerows(history)

    # Save metrics
    with open(
        results_dir / "metrics.json",
        "w"
    ) as file:

        json.dump({
            "best_epoch": best_epoch,
            "best_validation_accuracy": best_accuracy,
            "best_validation_macro_f1": history[
                best_epoch - 1
            ]["val_macro_f1"],
            "epochs": args.epochs,
            "train_samples": len(train_dataset),
            "validation_samples": len(val_dataset)
        }, file, indent=4)

    # Generate loss graph
    plt.figure(figsize=(8, 5))

    plt.plot(
        [row["epoch"] for row in history],
        [row["train_loss"] for row in history],
        label="Training Loss"
    )

    plt.plot(
        [row["epoch"] for row in history],
        [row["val_loss"] for row in history],
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("ST-GCN Training and Validation Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        results_dir / "loss.png",
        dpi=200
    )

    plt.close()

    # Generate accuracy graph
    plt.figure(figsize=(8, 5))

    plt.plot(
        [row["epoch"] for row in history],
        [row["val_accuracy"] for row in history]
    )

    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.title("ST-GCN Validation Accuracy")
    plt.grid(True)

    plt.savefig(
        results_dir / "validation_accuracy.png",
        dpi=200
    )

    plt.close()

    print("\nTraining completed!")
    print("Best epoch:", best_epoch)
    print(f"Best validation accuracy: {best_accuracy:.2%}")

    print("\nResults saved in the results/ folder.")


if __name__ == "__main__":
    main()