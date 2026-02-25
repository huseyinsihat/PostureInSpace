"""
Submission guard for per-frame API constraints.

Encodes:
- one submission per frame
- optional per-frame object count limit
"""

from dataclasses import dataclass
from typing import Dict, Optional, Set


@dataclass
class SubmissionDecision:
    allowed: bool
    reason: str


class FrameSubmissionGuard:
    def __init__(self, max_predictions_per_frame: Optional[int] = None):
        self.max_predictions_per_frame = max_predictions_per_frame
        self.submitted_frames: Set[str] = set()
        self.stats = {
            "total_attempts": 0,
            "allowed": 0,
            "blocked_duplicate": 0,
            "blocked_limit": 0,
        }

    def evaluate(self, frame_id: str, predicted_count: int) -> SubmissionDecision:
        self.stats["total_attempts"] += 1

        if frame_id in self.submitted_frames:
            self.stats["blocked_duplicate"] += 1
            return SubmissionDecision(False, "duplicate_frame_submission")

        if (
            self.max_predictions_per_frame is not None
            and predicted_count > self.max_predictions_per_frame
        ):
            self.stats["blocked_limit"] += 1
            return SubmissionDecision(False, "per_frame_limit_exceeded")

        self.submitted_frames.add(frame_id)
        self.stats["allowed"] += 1
        return SubmissionDecision(True, "ok")

    def reset(self) -> None:
        self.submitted_frames.clear()
        self.stats = {
            "total_attempts": 0,
            "allowed": 0,
            "blocked_duplicate": 0,
            "blocked_limit": 0,
        }

    def get_statistics(self) -> Dict:
        return dict(self.stats)
