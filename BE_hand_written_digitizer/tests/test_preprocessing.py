import cv2
import numpy as np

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


def test_diagram_detection_ignores_regular_notebook_ruling():
    binary = np.zeros((500, 700), dtype=np.uint8)
    for y in range(35, 475, 40):
        cv2.line(binary, (25, y), (675, y), 255, 2)
    cv2.line(binary, (25, 30), (25, 480), 255, 3)
    cv2.line(binary, (675, 30), (675, 480), 255, 3)

    boxes = _diagram_boxes(binary)

    assert not any(width > 600 and height > 400 for _, _, width, height in boxes)
