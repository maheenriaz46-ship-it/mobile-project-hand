import numpy as np

from app.ocr_components import pipeline
from app.ocr_components.fusion import CnnHypothesis, fuse_sequence_with_cnn


def _mock_pipeline_inputs(monkeypatch, line):
    cleaned = np.full((30, 160), 255, dtype=np.uint8)
    monkeypatch.setattr(
        pipeline,
        "prepare_text_region",
        lambda _region: (line, cleaned),
    )
    monkeypatch.setattr(pipeline, "is_plausible_text_region", lambda _region: True)
    monkeypatch.setattr(
        pipeline,
        "segment_words",
        lambda _region: [(0, 0, 25, 20), (35, 0, 30, 20), (75, 0, 30, 20)],
    )
    monkeypatch.setattr(pipeline, "_match_calibrated_line", lambda _region: (None, 0.0))


def test_sequence_model_receives_complete_line_crop(monkeypatch):
    line = np.full((30, 160, 3), 255, dtype=np.uint8)
    _mock_pipeline_inputs(monkeypatch, line)
    recognized_inputs = []
    monkeypatch.setattr(
        pipeline,
        "_recognize_lines_with_confidence",
        lambda regions: (
            recognized_inputs.extend(regions)
            or [("The complete handwritten line", 0.9)]
        ),
    )
    monkeypatch.setattr(
        pipeline,
        "extract_cnn_hypotheses_batch",
        lambda _regions: (_ for _ in ()).throw(ImportError("CNN unavailable")),
    )

    result = pipeline.extract_text_from_regions([line])

    assert len(recognized_inputs) == 1
    assert recognized_inputs[0].shape == line.shape
    assert result == [("The complete handwritten line", False)]


def test_unreliable_sequence_guess_is_not_replaced_by_cnn_text(monkeypatch):
    line = np.full((30, 160, 3), 255, dtype=np.uint8)
    _mock_pipeline_inputs(monkeypatch, line)
    monkeypatch.delenv("OCR_MIN_LINE_CONFIDENCE", raising=False)
    monkeypatch.delenv("OCR_MIN_WORD_CONFIDENCE", raising=False)
    monkeypatch.setattr(
        pipeline,
        "_recognize_lines_with_confidence",
        lambda _regions: [("Unrelated fluent guess", 0.54)],
    )
    monkeypatch.setattr(
        pipeline,
        "extract_cnn_hypotheses_batch",
        lambda _regions: (_ for _ in ()).throw(AssertionError("must not run")),
    )

    result = pipeline.extract_text_from_regions([line])

    assert result == [("", False)]


def test_moderately_confident_line_is_kept_when_cnn_is_unavailable(monkeypatch):
    line = np.full((30, 160, 3), 255, dtype=np.uint8)
    _mock_pipeline_inputs(monkeypatch, line)
    monkeypatch.delenv("OCR_MIN_LINE_CONFIDENCE", raising=False)
    monkeypatch.delenv("OCR_MIN_WORD_CONFIDENCE", raising=False)
    monkeypatch.setattr(
        pipeline,
        "_recognize_lines_with_confidence",
        lambda _regions: [("Non-parametric, no fixed shape or formula", 0.60)],
    )
    monkeypatch.setattr(
        pipeline,
        "extract_cnn_hypotheses_batch",
        lambda _regions: (_ for _ in ()).throw(ImportError("CNN unavailable")),
    )

    result = pipeline.extract_text_from_regions([line])

    assert result == [("Non-parametric, no fixed shape or formula", False)]


def test_letters_only_fusion_does_not_replace_digits():
    hypothesis = CnnHypothesis("IO", "IO", [0.99, 0.99])

    result = fuse_sequence_with_cnn(
        "10",
        0.5,
        hypothesis,
        letters_only=True,
    )

    assert result == "10"


def test_letters_only_fusion_repairs_low_confidence_letter_and_preserves_case():
    hypothesis = CnnHypothesis("G", "G", [0.99])

    result = fuse_sequence_with_cnn(
        "c",
        0.5,
        hypothesis,
        letters_only=True,
    )

    assert result == "g"


def test_letters_model_is_used_when_62_class_cnn_is_unavailable(monkeypatch):
    line = np.full((30, 160, 3), 255, dtype=np.uint8)
    _mock_pipeline_inputs(monkeypatch, line)
    monkeypatch.setattr(
        pipeline,
        "_recognize_lines_with_confidence",
        lambda _regions: [("c", 0.60)],
    )
    monkeypatch.setattr(
        pipeline,
        "extract_cnn_hypotheses_batch",
        lambda _regions: (_ for _ in ()).throw(ImportError("TensorFlow unavailable")),
    )
    monkeypatch.setattr(
        pipeline,
        "extract_letters_hypotheses_batch",
        lambda _regions: [CnnHypothesis("G", "G", [0.99])],
    )

    result = pipeline.extract_text_from_regions([line])

    assert result == [("g", False)]
