from src.task1_detection.motion_tracker import MotionTracker


def test_motion_tracker_temporal_window():
    tracker = MotionTracker(window_size=5, motion_threshold=2.0, min_frames_for_decision=2)

    detections_frame_1 = [{"class": "vehicle", "bbox": [0, 0, 10, 10], "confidence": 0.9}]
    detections_frame_2 = [{"class": "vehicle", "bbox": [5, 0, 15, 10], "confidence": 0.9}]

    result1 = tracker.update(detections_frame_1, frame_id=1, global_translation=(0, 0, 0))
    result2 = tracker.update(detections_frame_2, frame_id=2, global_translation=(0, 0, 0))

    assert result1[0]["motion_status"] in {0, 1}
    assert result2[0]["motion_status"] in {0, 1}
