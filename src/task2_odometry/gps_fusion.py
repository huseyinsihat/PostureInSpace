"""
Task-2 GPS and VO fusion.

This module handles:
- health=1 calibration period
- health=0 smooth takeover period
- deterministic fallback for VO dropouts
"""

from collections import deque
from typing import Dict, Optional, Tuple

import numpy as np


class GPSVOFusion:
    def __init__(
        self,
        vo_system,
        transition_window: int = 12,
        fallback_damping: float = 0.9,
        max_vo_step_m: float = 4.0,
    ):
        self.vo = vo_system
        self.transition_window = transition_window
        self.fallback_damping = fallback_damping
        self.max_vo_step_m = max_vo_step_m

        self.current_health = 1
        self.previous_health = 1
        self.frames_since_transition = 0

        self.last_reference_translation: Optional[np.ndarray] = None
        self.estimated_position = np.zeros(3, dtype=np.float64)
        self.dead_reckon_velocity = np.zeros(3, dtype=np.float64)
        self.reference_velocity_buffer = deque(maxlen=12)

        self.stats = {
            "total_frames": 0,
            "gps_frames": 0,
            "vo_frames": 0,
            "transition_frames": 0,
            "health_changes": 0,
            "fallback_frames": 0,
        }

    def process_frame(
        self,
        frame: np.ndarray,
        gps_health: int,
        reference_translation: Tuple[float, float, float],
    ) -> Tuple[float, float, float]:
        self.stats["total_frames"] += 1

        if gps_health != self.current_health:
            self._handle_health_transition(gps_health)

        self.previous_health = self.current_health
        self.current_health = gps_health

        if gps_health == 1:
            return self._process_gps_healthy(frame, reference_translation)
        return self._process_gps_interrupted(frame)

    def _handle_health_transition(self, new_health: int) -> None:
        self.stats["health_changes"] += 1
        self.frames_since_transition = 0

        if new_health == 0:
            if self.reference_velocity_buffer:
                self.dead_reckon_velocity = np.median(
                    np.array(self.reference_velocity_buffer, dtype=np.float64), axis=0
                )
            else:
                self.dead_reckon_velocity = self.vo.velocity.copy()
            self.vo.set_position(tuple(self.estimated_position))

    def _process_gps_healthy(
        self, frame: np.ndarray, reference_translation: Tuple[float, float, float]
    ) -> Tuple[float, float, float]:
        self.stats["gps_frames"] += 1
        ref = np.array(reference_translation, dtype=np.float64)

        if self.last_reference_translation is not None:
            delta = ref - self.last_reference_translation
            self.reference_velocity_buffer.append(delta)
            self.dead_reckon_velocity = delta

        self.last_reference_translation = ref
        self.estimated_position = ref
        self.vo.calibrate(frame, reference_translation)
        return tuple(self.estimated_position)

    def _process_gps_interrupted(self, frame: np.ndarray) -> Tuple[float, float, float]:
        self.stats["vo_frames"] += 1
        self.frames_since_transition += 1

        prev_position = self.estimated_position.copy()
        dead_reckon_pred = self.estimated_position + self.dead_reckon_velocity
        self.dead_reckon_velocity *= self.fallback_damping

        vo_position = self.vo.estimate(frame, use_calibration=True)
        if vo_position is None:
            self.stats["fallback_frames"] += 1
            self.estimated_position = dead_reckon_pred
            return tuple(self.estimated_position)

        vo_position_arr = np.array(vo_position, dtype=np.float64)
        vo_step = vo_position_arr - prev_position
        vo_step_norm = float(np.linalg.norm(vo_step))
        if vo_step_norm > self.max_vo_step_m > 0.0:
            vo_step = vo_step * (self.max_vo_step_m / max(vo_step_norm, 1e-6))
        vo_clipped = prev_position + vo_step

        alpha = min(1.0, self.frames_since_transition / max(1, self.transition_window))
        if self.frames_since_transition <= self.transition_window:
            self.stats["transition_frames"] += 1

        blended = (1.0 - alpha) * dead_reckon_pred + alpha * vo_clipped
        self.dead_reckon_velocity = blended - prev_position
        self.estimated_position = blended
        return tuple(self.estimated_position)

    def get_statistics(self) -> Dict:
        total = max(1, self.stats["total_frames"])
        return {
            **self.stats,
            "current_health": self.current_health,
            "current_position": tuple(self.estimated_position),
            "gps_ratio": self.stats["gps_frames"] / total,
            "vo_ratio": self.stats["vo_frames"] / total,
            "vo_stats": self.vo.get_statistics(),
        }

    def reset(self) -> None:
        self.vo.reset()
        self.current_health = 1
        self.previous_health = 1
        self.frames_since_transition = 0
        self.last_reference_translation = None
        self.estimated_position = np.zeros(3, dtype=np.float64)
        self.dead_reckon_velocity = np.zeros(3, dtype=np.float64)
        self.reference_velocity_buffer.clear()
        self.stats = {
            "total_frames": 0,
            "gps_frames": 0,
            "vo_frames": 0,
            "transition_frames": 0,
            "health_changes": 0,
            "fallback_frames": 0,
        }
