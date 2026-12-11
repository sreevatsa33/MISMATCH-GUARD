import hashlib
import sys
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.mismatch_guard.mnist_data import load_mnist


SEED = 20261211
EPOCHS = 5
BATCH_SIZE = 256
LEARNING_RATE = 0.001
HIDDEN_DIMS = [256, 128]
OUTPUT_DIR = Path("data/mnist")
CHECKPOINT_PATH = OUTPUT_DIR / "reference_mnist_mlp.pt"
METADATA_PATH = OUTPUT_DIR / "reference_mnist_mlp.json"


class MNISTClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(784, HIDDEN_DIMS[0]),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIMS[0], HIDDEN_DIMS[1]),
            nn.ReLU(),
            nn.Linear(HIDDEN_DIMS[1], 10),
        )

    def forward(self, images):
        return self.network(images)


def prepare_images(images):
    return torch.from_numpy(
        images.reshape(len(images), 784).astype(np.float32) / 255.0
    )


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    if torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("Device:", device)

    train_images, train_labels, test_images, test_labels = load_mnist()

    train_dataset = TensorDataset(
        prepare_images(train_images),
        torch.from_numpy(train_labels.astype(np.int64)),
    )

    test_dataset = TensorDataset(
        prepare_images(test_images),
        torch.from_numpy(test_labels.astype(np.int64)),
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=1024,
        shuffle=False,
        num_workers=0,
    )

    model = MNISTClassifier().to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
    )
    criterion = nn.CrossEntropyLoss()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += len(labels)

        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"loss={total_loss / total:.5f} "
            f"accuracy={correct / total:.5f}"
        )

    model.eval()
    test_correct = 0
    test_total = 0
    confusion = np.zeros((10, 10), dtype=np.int64)

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            predictions = model(images).argmax(dim=1)
            test_correct += (predictions == labels).sum().item()
            test_total += len(labels)

            for expected, predicted in zip(
                labels.cpu().numpy(),
                predictions.cpu().numpy(),
            ):
                confusion[int(expected), int(predicted)] += 1

    test_accuracy = test_correct / test_total

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.cpu().state_dict(),
            "seed": SEED,
            "architecture": HIDDEN_DIMS,
        },
        CHECKPOINT_PATH,
    )

    checkpoint_hash = hashlib.sha256(
        CHECKPOINT_PATH.read_bytes()
    ).hexdigest()

    metadata = {
        "dataset": "MNIST",
        "training_examples": len(train_dataset),
        "test_examples": len(test_dataset),
        "seed": SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "architecture": [784, *HIDDEN_DIMS, 10],
        "activation": "ReLU",
        "optimizer": "Adam",
        "loss": "CrossEntropyLoss",
        "device": str(device),
        "test_accuracy": test_accuracy,
        "checkpoint_sha256": checkpoint_hash,
        "confusion_matrix": confusion.tolist(),
    }

    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2) + "\n"
    )

    print("\n===== FINAL EVALUATION =====")
    print("Test accuracy:", f"{test_accuracy:.5%}")
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Metadata:", METADATA_PATH)
    print("SHA-256:", checkpoint_hash)


if __name__ == "__main__":
    main()
