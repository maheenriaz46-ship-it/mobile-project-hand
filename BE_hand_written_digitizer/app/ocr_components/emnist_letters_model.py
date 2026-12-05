"""Optional EMNIST Letters-only classifier used as a conservative OCR helper."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch import nn

from .cnn_model import prepare_character


class EmnistLettersCNN(nn.Module):
    """Small 26-class CNN compatible with the Kaggle EMNIST Letters CSV data."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(0.25),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, 256),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(256),
            nn.Dropout(0.5),
            nn.Linear(256, 26),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(images))


_model: EmnistLettersCNN | None = None
_model_lock = threading.Lock()


def load_emnist_letters_model() -> EmnistLettersCNN:
    """Load the optional letters model once; do not replace the 62-class model."""
    global _model
    if _model is not None:
        return _model
    with _model_lock:
        if _model is not None:
            return _model
        model_path = (
            Path(__file__).resolve().parents[1]
            / "trained_model"
            / "emnist_letters.pt"
        )
        if not model_path.exists():
            raise FileNotFoundError(
                f"EMNIST Letters model not found at {model_path}; "
                "train it with scripts/train_emnist_letters.py"
            )
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
        if checkpoint.get("num_classes") != 26:
            raise ValueError(f"Expected a 26-class model in {model_path}")
        model = EmnistLettersCNN()
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        _model = model
    return _model


def predict_letters(
    char_crops: List[np.ndarray],
    model: EmnistLettersCNN,
) -> List[Tuple[str, float]]:
    """Predict upright, isolated glyphs as uppercase letters and confidences."""
    if not char_crops:
        return []
    batch = np.stack([prepare_character(crop) for crop in char_crops])
    batch = np.transpose(batch, (0, 3, 1, 2)).copy()
    with torch.inference_mode():
        probabilities = torch.softmax(
            model(torch.from_numpy(batch)), dim=1
        ).cpu().numpy()
    return [
        (chr(int(np.argmax(row)) + ord("A")), float(np.max(row)))
        for row in probabilities
    ]
