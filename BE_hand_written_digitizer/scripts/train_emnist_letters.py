"""Train the optional EMNIST Letters helper from the downloaded Kaggle CSV."""

from __future__ import annotations

import argparse
import csv
import io
import zipfile
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from app.ocr_components.emnist_letters_model import EmnistLettersCNN


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = (
    PROJECT_ROOT
    / "dataset"
    / "kaggle_emnist_letters"
    / "emnist-letters-train.csv.zip"
)
DEFAULT_MODEL = (
    PROJECT_ROOT / "app" / "trained_model" / "emnist_letters.pt"
)


class LettersDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray) -> None:
        self.images = torch.from_numpy(images)
        self.labels = torch.from_numpy(labels.astype(np.int64, copy=False))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        image = self.images[index].to(torch.float32).unsqueeze(0).div_(255.0)
        return image, self.labels[index]


def load_training_csv(archive_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load all 26 labels and rotate raw EMNIST pixels clockwise to upright."""
    with zipfile.ZipFile(archive_path) as archive:
        bad_member = archive.testzip()
        if bad_member is not None:
            raise ValueError(f"Corrupt ZIP member: {bad_member}")
        csv_name = next(
            (name for name in archive.namelist() if name.endswith(".csv")),
            None,
        )
        if csv_name is None:
            raise ValueError(f"No CSV file found in {archive_path}")
        images = []
        labels = []
        with archive.open(csv_name) as raw:
            reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8"))
            for row_number, row in enumerate(reader, start=1):
                if len(row) != 785:
                    raise ValueError(
                        f"Expected 785 CSV fields at row {row_number}, "
                        f"found {len(row)}"
                    )
                label = int(row[0])
                if not 1 <= label <= 26:
                    raise ValueError(f"Invalid EMNIST label {label} at row {row_number}")
                pixels = np.asarray(row[1:], dtype=np.uint8)
                images.append(pixels.reshape(28, 28))
                labels.append(label - 1)

    image_array = np.asarray(images, dtype=np.uint8)
    label_array = np.asarray(labels, dtype=np.int64)
    if set(np.unique(label_array).tolist()) != set(range(26)):
        raise ValueError("Training CSV must contain all 26 letter classes")
    image_array = np.rot90(image_array, k=-1, axes=(1, 2)).copy()
    return image_array, label_array


def stratified_split(
    labels: np.ndarray,
    validation_fraction: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    training_indexes = []
    validation_indexes = []
    for label in np.unique(labels):
        indexes = np.flatnonzero(labels == label)
        rng.shuffle(indexes)
        validation_count = max(1, int(round(len(indexes) * validation_fraction)))
        validation_indexes.extend(indexes[:validation_count].tolist())
        training_indexes.extend(indexes[validation_count:].tolist())
    return (
        np.asarray(training_indexes, dtype=np.int64),
        np.asarray(validation_indexes, dtype=np.int64),
    )


def evaluate(
    model: EmnistLettersCNN,
    batches: DataLoader,
    device: torch.device,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    count = 0
    loss_function = nn.CrossEntropyLoss()
    with torch.inference_mode():
        for images, labels in batches:
            images = images.to(device)
            labels = labels.to(device)
            logits = model(images)
            total_loss += float(loss_function(logits, labels)) * len(labels)
            correct += int((logits.argmax(dim=1) == labels).sum())
            count += len(labels)
    return total_loss / count, correct / count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if not 0 < args.validation_fraction < 1:
        parser.error("--validation-fraction must be between 0 and 1")
    if not args.archive.is_file():
        raise FileNotFoundError(f"Training archive not found: {args.archive}")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    images, labels = load_training_csv(args.archive)
    training_indexes, validation_indexes = stratified_split(
        labels, args.validation_fraction, args.seed
    )
    dataset = LettersDataset(images, labels)
    generator = torch.Generator().manual_seed(args.seed)
    training_batches = DataLoader(
        Subset(dataset, training_indexes.tolist()),
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
    )
    validation_batches = DataLoader(
        Subset(dataset, validation_indexes.tolist()),
        batch_size=args.batch_size,
        shuffle=False,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EmnistLettersCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters())
    loss_function = nn.CrossEntropyLoss()
    best_accuracy = -1.0

    print(
        f"Training on {len(training_indexes)} samples; "
        f"validating on {len(validation_indexes)}; device={device}",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        training_loss = 0.0
        training_count = 0
        for batch_images, batch_labels in training_batches:
            batch_images = batch_images.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_images)
            loss = loss_function(logits, batch_labels)
            loss.backward()
            optimizer.step()
            training_loss += float(loss.detach()) * len(batch_labels)
            training_count += len(batch_labels)

        validation_loss, validation_accuracy = evaluate(
            model, validation_batches, device
        )
        print(
            f"epoch {epoch}/{args.epochs}: "
            f"train_loss={training_loss / training_count:.4f} "
            f"validation_loss={validation_loss:.4f} "
            f"validation_accuracy={validation_accuracy:.4%}",
            flush=True,
        )
        if validation_accuracy > best_accuracy:
            best_accuracy = validation_accuracy
            args.output.parent.mkdir(parents=True, exist_ok=True)
            temporary_path = args.output.with_suffix(".tmp")
            torch.save(
                {
                    "num_classes": 26,
                    "state_dict": {
                        key: value.detach().cpu()
                        for key, value in model.state_dict().items()
                    },
                    "validation_accuracy": best_accuracy,
                    "seed": args.seed,
                    "orientation": "clockwise",
                },
                temporary_path,
            )
            temporary_path.replace(args.output)
    print(
        f"Saved best letters model to {args.output} "
        f"(validation accuracy {best_accuracy:.4%})",
        flush=True,
    )


if __name__ == "__main__":
    main()
