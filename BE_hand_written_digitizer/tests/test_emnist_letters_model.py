import csv
import io
import zipfile

import numpy as np

from app.ocr_components.emnist_letters_model import EmnistLettersCNN
from scripts.train_emnist_letters import load_training_csv, stratified_split


def test_training_loader_reads_all_letters_and_orients_glyphs(tmp_path):
    raw_image = np.arange(28 * 28, dtype=np.uint8).reshape(28, 28)
    archive_path = tmp_path / "letters.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        text = io.StringIO(newline="")
        writer = csv.writer(text)
        for label in range(1, 27):
            writer.writerow([label, *raw_image.reshape(-1).tolist()])
        archive.writestr("emnist-letters-train.csv", text.getvalue())

    images, labels = load_training_csv(archive_path)

    assert images.shape == (26, 28, 28)
    assert labels.tolist() == list(range(26))
    np.testing.assert_array_equal(images[0], np.rot90(raw_image, k=-1))


def test_stratified_split_keeps_every_class_in_both_splits():
    labels = np.repeat(np.arange(26), 10)

    training, validation = stratified_split(labels, 0.2, seed=7)

    assert set(labels[training]) == set(range(26))
    assert set(labels[validation]) == set(range(26))


def test_letters_classifier_has_twenty_six_outputs():
    import torch

    model = EmnistLettersCNN()

    assert model(torch.zeros((2, 1, 28, 28))).shape == (2, 26)
