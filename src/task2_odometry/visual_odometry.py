"""
Task-2 visual odometry core.

Design goals:
- deterministic and inspectable
- frame-to-frame delta calibration against healthy GPS
- robust outlier rejection and temporal smoothing
"""

from collections import deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


class VisualOdometry:
    def __init__(
        self,
        feature_detector: str = "ORB",
        max_features: int = 2000,
        min_features: int = 100,
        ransac_threshold: float = 1.0,
        focal_length: float = 715.0,
        pp: Tuple[float, float] = (320.0, 240.0),
        smoothing_alpha: float = 0.35,
        max_step_m: float = 3.0,
        min_delta_norm: float = 1e-4,
    ):
        self.feature_detector_name = feature_detector
        self.max_features = max_features
        self.min_features = min_features
        self.ransac_threshold = ransac_threshold
        self.smoothing_alpha = smoothing_alpha
        self.max_step_m = max_step_m
        self.min_delta_norm = min_delta_norm

        self.K = np.array(
            [[focal_length, 0.0, pp[0]], [0.0, focal_length, pp[1]], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )

        self.detector = self._create_feature_detector()
        self.prev_keypoints = None
        self.prev_descriptors = None
        self.prev_reference_translation: Optional[np.ndarray] = None

        self.position = np.zeros(3, dtype=np.float64)
        self.velocity = np.zeros(3, dtype=np.float64)
        self.last_scaled_delta = np.zeros(3, dtype=np.float64)
        self.last_raw_delta = np.zeros(3, dtype=np.float64)

        self.scale_history = deque(maxlen=60)
        self.calibrated_scale = 1.0

        self.stats = {
            "total_frames": 0,
            "successful_estimates": 0,
            "calibration_updates": 0,
            "low_feature_count": 0,
            "estimation_failures": 0,
            "scale_outliers": 0,
        }

    def _create_feature_detector(self):
        if self.feature_detector_name == "ORB":
            return cv2.ORB_create(nfeatures=self.max_features)
        if self.feature_detector_name == "SIFT":
            return cv2.SIFT_create(nfeatures=self.max_features)
        if self.feature_detector_name == "AKAZE":
            return cv2.AKAZE_create()
        raise ValueError(f"Unsupported feature detector: {self.feature_detector_name}")

    def _detect(self, frame: np.ndarray):
        keypoints, descriptors = self.detector.detectAndCompute(frame, None)
        return keypoints, descriptors

    def _match_features(self, desc1: np.ndarray, desc2: np.ndarray) -> List:
        if self.feature_detector_name in {"ORB", "AKAZE"}:
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        else:
            matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

        matches = matcher.knnMatch(desc1, desc2, k=2)
        good_matches = []
        for pair in matches:
            if len(pair) != 2:
                continue
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good_matches.append(m)
        return good_matches

    def _bootstrap_if_needed(self, frame: np.ndarray) -> bool:
        if self.prev_descriptors is not None and self.prev_keypoints is not None:
            return False
        keypoints, descriptors = self._detect(frame)
        self.prev_keypoints = keypoints
        self.prev_descriptors = descriptors
        return True

    def _estimate_raw_delta(self, frame: np.ndarray) -> Optional[np.ndarray]:
        self.stats["total_frames"] += 1

        if self._bootstrap_if_needed(frame):
            return None

        keypoints, descriptors = self._detect(frame)
        if descriptors is None or keypoints is None or len(keypoints) < self.min_features:
            self.stats["low_feature_count"] += 1
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return None

        if self.prev_descriptors is None or self.prev_keypoints is None:
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return None

        matches = self._match_features(self.prev_descriptors, descriptors)
        if len(matches) < self.min_features:
            self.stats["low_feature_count"] += 1
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return None

        pts_prev = np.float32([self.prev_keypoints[m.queryIdx].pt for m in matches])
        pts_curr = np.float32([keypoints[m.trainIdx].pt for m in matches])

        E, mask = cv2.findEssentialMat(
            pts_prev,
            pts_curr,
            self.K,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=self.ransac_threshold,
        )
        if E is None:
            self.stats["estimation_failures"] += 1
            self.prev_keypoints = keypoints
            self.prev_descriptors = descriptors
            return None

        _, _, t, _ = cv2.recoverPose(E, pts_prev, pts_curr, self.K, mask=mask)
        self.prev_keypoints = keypoints
        self.prev_descriptors = descriptors

        raw_delta = np.array([t[0, 0], t[1, 0], t[2, 0]], dtype=np.float64)
        self.last_raw_delta = raw_delta
        return raw_delta

    def _is_scale_outlier(self, scale: float) -> bool:
        if len(self.scale_history) < 8:
            return False
        history = np.array(self.scale_history, dtype=np.float64)
        median = float(np.median(history))
        mad = float(np.median(np.abs(history - median))) + 1e-6
        robust_z = abs(scale - median) / (1.4826 * mad)
        return robust_z > 3.5

    def _smooth_delta(self, delta: np.ndarray) -> np.ndarray:
        smoothed = (
            self.smoothing_alpha * delta
            + (1.0 - self.smoothing_alpha) * self.last_scaled_delta
        )
        self.last_scaled_delta = smoothed
        return smoothed

    def set_position(self, position: Tuple[float, float, float]) -> None:
        self.position = np.array(position, dtype=np.float64)

    def calibrate(
        self, frame: np.ndarray, reference_translation: Tuple[float, float, float]
    ) -> bool:
        ref = np.array(reference_translation, dtype=np.float64)

        if self.prev_reference_translation is None:
            self.prev_reference_translation = ref
            self.set_position(reference_translation)
            self._bootstrap_if_needed(frame)
            return True

        raw_delta = self._estimate_raw_delta(frame)
        delta_ref = ref - self.prev_reference_translation
        self.prev_reference_translation = ref
        self.set_position(reference_translation)

        if raw_delta is None:
            return False

        ref_norm = float(np.linalg.norm(delta_ref))
        vo_norm = float(np.linalg.norm(raw_delta))
        if ref_norm > self.min_delta_norm and vo_norm > self.min_delta_norm:
            candidate_scale = ref_norm / vo_norm
            if not self._is_scale_outlier(candidate_scale):
                self.scale_history.append(candidate_scale)
                self.calibrated_scale = float(np.median(self.scale_history))
                self.stats["calibration_updates"] += 1
            else:
                self.stats["scale_outliers"] += 1

        scaled_delta = raw_delta * self.calibrated_scale
        smoothed = self._smooth_delta(scaled_delta)
        self.velocity = smoothed
        return True

    def estimate(
        self, frame: np.ndarray, use_calibration: bool = True
    ) -> Optional[Tuple[float, float, float]]:
        raw_delta = self._estimate_raw_delta(frame)
        if raw_delta is None:
            self.stats["estimation_failures"] += 1
            return None

        scale = self.calibrated_scale if use_calibration else 1.0
        scaled_delta = raw_delta * scale

        step_norm = float(np.linalg.norm(scaled_delta))
        if step_norm > self.max_step_m > 0.0:
            scaled_delta = scaled_delta * (self.max_step_m / max(step_norm, 1e-6))

        smoothed = self._smooth_delta(scaled_delta)
        self.position += smoothed
        self.velocity = smoothed
        self.stats["successful_estimates"] += 1
        return tuple(self.position)

    def get_statistics(self) -> Dict:
        success_rate = (
            self.stats["successful_estimates"] / self.stats["total_frames"]
            if self.stats["total_frames"] > 0
            else 0.0
        )
        return {
            **self.stats,
            "success_rate": success_rate,
            "calibrated_scale": self.calibrated_scale,
            "scale_samples": len(self.scale_history),
            "current_position": tuple(self.position),
            "current_velocity": tuple(self.velocity),
        }

    def reset(self) -> None:
        self.prev_keypoints = None
        self.prev_descriptors = None
        self.prev_reference_translation = None
        self.position = np.zeros(3, dtype=np.float64)
        self.velocity = np.zeros(3, dtype=np.float64)
        self.last_scaled_delta = np.zeros(3, dtype=np.float64)
        self.last_raw_delta = np.zeros(3, dtype=np.float64)
        self.scale_history.clear()
        self.calibrated_scale = 1.0
        self.stats = {
            "total_frames": 0,
            "successful_estimates": 0,
            "calibration_updates": 0,
            "low_feature_count": 0,
            "estimation_failures": 0,
            "scale_outliers": 0,
        }
