"""
Vehicle motion tracker.

Motion state is estimated over a temporal window and can compensate camera
motion using global translation deltas from Task-2.
"""

from collections import defaultdict, deque
from typing import Dict, List, Optional, Set, Tuple

import numpy as np


class MotionTracker:
    def __init__(
        self,
        window_size: int = 7,
        motion_threshold: float = 10.0,
        association_distance_threshold: float = 50.0,
        max_disappeared: int = 5,
        min_frames_for_decision: int = 3,
        ego_compensation_gain: float = 25.0,
    ):
        self.window_size = window_size
        self.motion_threshold = motion_threshold
        self.association_distance_threshold = association_distance_threshold
        self.max_disappeared = max_disappeared
        self.min_frames_for_decision = min_frames_for_decision
        self.ego_compensation_gain = ego_compensation_gain

        self.tracks: Dict[int, Dict] = {}
        self.next_track_id = 0
        self.disappeared = defaultdict(int)
        self.prev_global_translation: Optional[np.ndarray] = None

    def update(
        self,
        detections: List[Dict],
        frame_id: int,
        global_translation: Optional[Tuple[float, float, float]] = None,
    ) -> List[Dict]:
        vehicles = [det for det in detections if det.get("class") == "vehicle"]
        current_global = (
            np.array(global_translation, dtype=np.float64)
            if global_translation is not None
            else None
        )

        ego_delta_pixels = 0.0
        if current_global is not None and self.prev_global_translation is not None:
            ego_delta_pixels = (
                float(np.linalg.norm(current_global - self.prev_global_translation))
                * self.ego_compensation_gain
            )

        matched_track_ids: Set[int] = set()
        results: List[Dict] = []

        if vehicles:
            associations = self._associate_detections_to_tracks(vehicles)
            for detection, track_id in associations:
                matched_track_ids.add(track_id)
                self._update_track(track_id, detection)
                motion_status = self._calculate_motion_status(
                    track_id=track_id, ego_delta_pixels=ego_delta_pixels
                )
                det_copy = detection.copy()
                det_copy["track_id"] = track_id
                det_copy["motion_status"] = motion_status
                det_copy["frame_id"] = frame_id
                results.append(det_copy)

        self._update_disappeared_tracks(matched_track_ids)
        self.prev_global_translation = current_global
        return results

    @staticmethod
    def _calculate_centroid(bbox: List[float]) -> Tuple[float, float]:
        x1, y1, x2, y2 = bbox
        return (x1 + x2) / 2.0, (y1 + y2) / 2.0

    @staticmethod
    def _distance(
        centroid1: Tuple[float, float], centroid2: Tuple[float, float]
    ) -> float:
        return float(
            np.sqrt((centroid1[0] - centroid2[0]) ** 2 + (centroid1[1] - centroid2[1]) ** 2)
        )

    def _associate_detections_to_tracks(
        self, detections: List[Dict]
    ) -> List[Tuple[Dict, int]]:
        matched: List[Tuple[Dict, int]] = []

        if not self.tracks:
            for det in detections:
                track_id = self._create_new_track(det)
                matched.append((det, track_id))
            return matched

        used_track_ids: Set[int] = set()
        for det in detections:
            det_centroid = self._calculate_centroid(det["bbox"])
            best_track_id = None
            min_distance = float("inf")

            for track_id, track_info in self.tracks.items():
                if track_id in used_track_ids:
                    continue
                last_centroid = track_info["centroids"][-1]
                distance = self._distance(det_centroid, last_centroid)
                if distance < min_distance:
                    min_distance = distance
                    best_track_id = track_id

            if (
                best_track_id is not None
                and min_distance <= self.association_distance_threshold
            ):
                used_track_ids.add(best_track_id)
                matched.append((det, best_track_id))
            else:
                new_id = self._create_new_track(det)
                used_track_ids.add(new_id)
                matched.append((det, new_id))

        return matched

    def _create_new_track(self, detection: Dict) -> int:
        track_id = self.next_track_id
        self.next_track_id += 1
        centroid = self._calculate_centroid(detection["bbox"])

        self.tracks[track_id] = {
            "centroids": deque([centroid], maxlen=self.window_size),
            "bboxes": deque([detection["bbox"]], maxlen=self.window_size),
            "frame_count": 1,
        }
        self.disappeared[track_id] = 0
        return track_id

    def _update_track(self, track_id: int, detection: Dict) -> None:
        if track_id not in self.tracks:
            self._create_new_track(detection)
            return

        centroid = self._calculate_centroid(detection["bbox"])
        self.tracks[track_id]["centroids"].append(centroid)
        self.tracks[track_id]["bboxes"].append(detection["bbox"])
        self.tracks[track_id]["frame_count"] += 1
        self.disappeared[track_id] = 0

    def _update_disappeared_tracks(self, matched_track_ids: Set[int]) -> None:
        to_delete = []
        for track_id in list(self.tracks.keys()):
            if track_id in matched_track_ids:
                continue
            self.disappeared[track_id] += 1
            if self.disappeared[track_id] > self.max_disappeared:
                to_delete.append(track_id)

        for track_id in to_delete:
            self.tracks.pop(track_id, None)
            self.disappeared.pop(track_id, None)

    def _calculate_motion_status(self, track_id: int, ego_delta_pixels: float) -> int:
        if track_id not in self.tracks:
            return 0

        centroids = list(self.tracks[track_id]["centroids"])
        if len(centroids) < self.min_frames_for_decision:
            return 0

        step_displacements = [
            self._distance(centroids[i - 1], centroids[i]) for i in range(1, len(centroids))
        ]
        avg_displacement = float(np.mean(step_displacements))
        compensated = max(0.0, avg_displacement - ego_delta_pixels)
        return 1 if compensated >= self.motion_threshold else 0

    def get_track_statistics(self) -> Dict:
        moving = 0
        stationary = 0
        undecided = 0
        for track_id in self.tracks:
            motion = self._calculate_motion_status(track_id, ego_delta_pixels=0.0)
            if motion == 1:
                moving += 1
            elif motion == 0:
                stationary += 1
            else:
                undecided += 1

        return {
            "active_tracks": len(self.tracks),
            "moving": moving,
            "stationary": stationary,
            "undecided": undecided,
            "total_track_ids_used": self.next_track_id,
        }

    def reset(self) -> None:
        self.tracks = {}
        self.next_track_id = 0
        self.disappeared = defaultdict(int)
        self.prev_global_translation = None
