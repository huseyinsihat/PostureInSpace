import numpy as np

from src.task3_matching.zero_shot_tracker import ZeroShotTracker


class StubGlobalDescriptor:
    def extract_embedding(self, image):
        return np.ones(4, dtype=np.float32)

    def find_top_k_matches(self, query_embedding, candidate_embeddings, k=1):
        return [(0, 0.9)]


class StubLocalMatcher:
    def match_and_verify(self, reference_image, query_image):
        return {"is_match": True, "confidence": 0.9, "num_inliers": 20, "bbox": [0, 0, 10, 10]}


def test_zero_shot_uses_fallback_when_detection_missing():
    tracker = ZeroShotTracker(
        global_descriptor=StubGlobalDescriptor(),
        local_matcher=StubLocalMatcher(),
        enable_fallback_scan=True,
        max_fallback_regions=5,
    )
    tracker.add_reference("ref_1", np.zeros((16, 16, 3), dtype=np.uint8))

    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    matches = tracker.track_references_in_frame(frame=frame, detections=[])

    assert len(matches) >= 1
    stats = tracker.get_statistics()
    assert stats["fallback_used"] >= 1
