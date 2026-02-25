from src.utils.metrics import Metrics


def test_map_and_iou_threshold_behavior():
    detections = {
        "person": [
            {"class": "person", "confidence": 0.9, "bbox": [0, 0, 10, 10]},
            {"class": "person", "confidence": 0.6, "bbox": [30, 30, 40, 40]},
        ]
    }
    ground_truths = {"person": [{"class": "person", "bbox": [0, 0, 10, 10]}]}

    result = Metrics.calculate_map(detections, ground_truths, iou_threshold=0.5)
    assert "mAP" in result
    assert result["person"] > 0.0


def test_translation_error_series():
    predicted = [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0)]
    ground_truth = [(0.0, 0.0, 0.0), (2.0, 2.0, 2.0)]
    mean_error = Metrics.calculate_average_translation_error(predicted, ground_truth)
    assert mean_error > 0.0
