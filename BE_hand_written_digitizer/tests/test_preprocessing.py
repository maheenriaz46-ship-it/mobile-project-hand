import cv2
import numpy as np

from app.ocr_components.region_preparation import prepare_text_region
from app.services.preprocessing import _diagram_boxes, _text_line_boxes


def test_text_line_boxes_ignore_sparse_row_noise():
    binary = np.zeros((120, 300), dtype=np.uint8)
    binary[20:32, 40:44] = 255
    binary[20:32, 90:94] = 255
    binary[20:32, 140:144] = 255
    binary[60:72, 40:44] = 255
    binary[60:72, 90:94] = 255
    binary[60:72, 140:144] = 255

    # A few residual pixels in every row used to connect both text lines.
    binary[35:57, 10:13] = 255

    boxes = _text_line_boxes(binary)

    assert len(boxes) == 2
    assert boxes[0][1] < boxes[1][1]


def test_text_line_boxes_keep_handwriting_at_the_top_of_the_page():
    binary = np.zeros((160, 300), dtype=np.uint8)
    binary[6:20, 40:44] = 255
    binary[6:20, 90:94] = 255
    binary[6:20, 140:144] = 255
    binary[55:69, 40:44] = 255
    binary[55:69, 90:94] = 255
    binary[55:69, 140:144] = 255

    boxes = _text_line_boxes(binary)

    assert len(boxes) == 2
    assert boxes[0][1] <= 6


def test_sequence_ocr_uses_cleaned_high_contrast_crop_by_default(monkeypatch):
    monkeypatch.delenv("OCR_SEQUENCE_USE_ORIGINAL", raising=False)
    image = np.full((64, 240, 3), 255, dtype=np.uint8)
    cv2.putText(
        image,
        "KNN notes",
        (8, 39),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (110, 80, 155),
        2,
        cv2.LINE_AA,
    )
    cv2.line(image, (3, 47), (237, 47), (180, 180, 180), 1)

    sequence_region, _ = prepare_text_region(image)

    colors = set(map(tuple, np.unique(sequence_region.reshape(-1, 3), axis=0)))
    assert colors <= {(12, 12, 12), (255, 255, 255)}
    assert (12, 12, 12) in colors


def test_diagram_detection_ignores_regular_notebook_ruling():
    binary = np.zeros((500, 700), dtype=np.uint8)
    for y in range(35, 475, 40):
        cv2.line(binary, (25, y), (675, y), 255, 2)
    cv2.line(binary, (25, 30), (25, 480), 255, 3)
    cv2.line(binary, (675, 30), (675, 480), 255, 3)

    boxes = _diagram_boxes(binary)

    assert not any(width > 600 and height > 400 for _, _, width, height in boxes)
