"""
Integrated TEKNOFEST system.

The pipeline follows competition constraints and keeps JSON serialization in a
single schema path.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from uuid import uuid4

import cv2
import numpy as np

try:
    from src.task1_detection.landing_status import LandingStatusChecker
    from src.task1_detection.motion_tracker import MotionTracker
    from src.task1_detection.yolo_detector import YOLODetector
    from src.task2_odometry.gps_fusion import GPSVOFusion
    from src.task2_odometry.visual_odometry import VisualOdometry
    from src.task3_matching.global_descriptor import GlobalDescriptor
    from src.task3_matching.local_matcher import LocalMatcher
    from src.task3_matching.zero_shot_tracker import ZeroShotTracker
    from src.utils.json_handler import JSONHandler
    from src.utils.submission_guard import FrameSubmissionGuard
except ImportError:
    from task1_detection.landing_status import LandingStatusChecker
    from task1_detection.motion_tracker import MotionTracker
    from task1_detection.yolo_detector import YOLODetector
    from task2_odometry.gps_fusion import GPSVOFusion
    from task2_odometry.visual_odometry import VisualOdometry
    from task3_matching.global_descriptor import GlobalDescriptor
    from task3_matching.local_matcher import LocalMatcher
    from task3_matching.zero_shot_tracker import ZeroShotTracker
    from utils.json_handler import JSONHandler
    from utils.submission_guard import FrameSubmissionGuard


class TeknoFestSystem:
    def __init__(
        self,
        detection_model: str = "yolo26n.pt",
        detection_conf: float = 0.35,
        vo_feature_type: str = "ORB",
        focal_length: float = 715.0,
        global_model: str = "dinov2",
        local_feature: str = "SIFT",
        class_mapping_path: str = "configs/competition_classes.json",
        runtime_limits_path: str = "configs/runtime_limits.json",
        device: str = "cuda",
        strict_competition_classes: bool = False,
        verbose: bool = True,
    ):
        self.device = device
        self.verbose = verbose
        self.initialized = False
        self.frame_count = 0
        self.strict_competition_classes = strict_competition_classes

        self.config = {
            "detection_model": detection_model,
            "detection_conf": detection_conf,
            "vo_feature_type": vo_feature_type,
            "focal_length": focal_length,
            "global_model": global_model,
            "local_feature": local_feature,
            "class_mapping_path": class_mapping_path,
            "runtime_limits_path": runtime_limits_path,
            "device": device,
            "strict_competition_classes": strict_competition_classes,
        }

        self.class_mapping = self._load_json_file(class_mapping_path, {}).get(
            "class_aliases", {}
        )
        runtime_limits = self._load_json_file(runtime_limits_path, {})
        self.submission_guard = FrameSubmissionGuard(
            max_predictions_per_frame=runtime_limits.get("max_predictions_per_frame")
        )

        self.detector: Optional[YOLODetector] = None
        self.landing_checker: Optional[LandingStatusChecker] = None
        self.motion_tracker: Optional[MotionTracker] = None
        self.vo: Optional[VisualOdometry] = None
        self.gps_fusion: Optional[GPSVOFusion] = None
        self.global_desc: Optional[GlobalDescriptor] = None
        self.local_matcher: Optional[LocalMatcher] = None
        self.zero_shot_tracker: Optional[ZeroShotTracker] = None

    @staticmethod
    def _load_json_file(path: str, default: Dict) -> Dict:
        file = Path(path)
        if not file.exists():
            return default
        try:
            return json.loads(file.read_text(encoding="utf-8"))
        except Exception:
            return default

    def initialize(self) -> None:
        self.detector = YOLODetector(
            model_path=self.config["detection_model"],
            confidence_threshold=self.config["detection_conf"],
            device=self.device,
            class_name_mapping=self.class_mapping,
            strict_competition_classes=self.strict_competition_classes,
        )

        self.landing_checker = LandingStatusChecker(
            iou_threshold=0.001,
            edge_tolerance_px=2,
            perspective_y_ratio=0.12,
        )
        self.motion_tracker = MotionTracker(
            window_size=7,
            motion_threshold=8.0,
            min_frames_for_decision=3,
            ego_compensation_gain=25.0,
        )

        self.vo = VisualOdometry(
            feature_detector=self.config["vo_feature_type"],
            focal_length=self.config["focal_length"],
            max_features=2000,
            min_features=100,
            smoothing_alpha=0.35,
            max_step_m=3.0,
        )
        self.gps_fusion = GPSVOFusion(
            vo_system=self.vo,
            transition_window=12,
            fallback_damping=0.9,
            max_vo_step_m=4.0,
        )

        self.global_desc = GlobalDescriptor(
            model_name=self.config["global_model"],
            model_size="small",
            device=self.device,
        )
        self.local_matcher = LocalMatcher(
            feature_type=self.config["local_feature"],
            max_features=1000,
        )
        self.zero_shot_tracker = ZeroShotTracker(
            global_descriptor=self.global_desc,
            local_matcher=self.local_matcher,
            top_k_candidates=3,
            confidence_threshold=0.5,
            enable_fallback_scan=True,
        )

        self.initialized = True

    def add_reference(self, reference_id: str, reference_image: np.ndarray) -> None:
        if not self.initialized or self.zero_shot_tracker is None:
            raise RuntimeError("System is not initialized.")
        self.zero_shot_tracker.add_reference(reference_id, reference_image)

    def process_frame(
        self,
        frame: np.ndarray,
        gps_health: int,
        reference_translation: Tuple[float, float, float],
        frame_id: Optional[int] = None,
    ) -> Dict:
        if not self.initialized:
            raise RuntimeError("System is not initialized.")

        self.frame_count += 1
        if frame_id is None:
            frame_id = self.frame_count

        detections_all = self.detector.detect(frame) if self.detector else []
        frame_gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        estimated_position = (
            self.gps_fusion.process_frame(frame_gray, gps_health, reference_translation)
            if self.gps_fusion
            else reference_translation
        )

        landing_areas = (
            self.landing_checker.process_all_landing_areas(
                detections=detections_all,
                image_shape=frame.shape[:2],
            )
            if self.landing_checker
            else []
        )

        vehicle_detections = [
            det for det in detections_all if det.get("class") == "vehicle"
        ]
        vehicles_with_motion = (
            self.motion_tracker.update(
                detections=vehicle_detections,
                frame_id=frame_id,
                global_translation=estimated_position,
            )
            if self.motion_tracker
            else []
        )

        detections_for_output = self._merge_detections(
            base_detections=detections_all,
            landing_areas=landing_areas,
            vehicles_with_motion=vehicles_with_motion,
        )

        matched_references = (
            self.zero_shot_tracker.track_references_in_frame(
                frame=frame, detections=detections_all
            )
            if self.zero_shot_tracker
            else []
        )

        return {
            "frame_id": frame_id,
            "gps_health": gps_health,
            "detected_objects": detections_for_output,
            "detected_translations": {
                "x": float(estimated_position[0]),
                "y": float(estimated_position[1]),
                "z": float(estimated_position[2]),
            },
            "matched_references": matched_references,
            "all_detections_raw": detections_all,
        }

    @staticmethod
    def _bbox_iou(bbox1: List[float], bbox2: List[float]) -> float:
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2
        intersect_xmin = max(x1_min, x2_min)
        intersect_ymin = max(y1_min, y2_min)
        intersect_xmax = min(x1_max, x2_max)
        intersect_ymax = min(y1_max, y2_max)
        intersect_w = max(0.0, intersect_xmax - intersect_xmin)
        intersect_h = max(0.0, intersect_ymax - intersect_ymin)
        intersect_area = intersect_w * intersect_h
        area1 = max(0.0, x1_max - x1_min) * max(0.0, y1_max - y1_min)
        area2 = max(0.0, x2_max - x2_min) * max(0.0, y2_max - y2_min)
        union = area1 + area2 - intersect_area
        if union <= 0.0:
            return 0.0
        return float(intersect_area / union)

    def _merge_detections(
        self,
        base_detections: List[Dict],
        landing_areas: List[Dict],
        vehicles_with_motion: List[Dict],
    ) -> List[Dict]:
        allowed_classes = {"person", "vehicle", "UAP", "UAI"}
        merged: List[Dict] = []

        for det in base_detections:
            class_name = det.get("class")
            if class_name not in allowed_classes:
                continue

            det_copy = det.copy()
            det_copy.setdefault("landing_status", -1)
            det_copy.setdefault("motion_status", -1)

            if class_name in {"UAP", "UAI"}:
                best = None
                best_iou = 0.0
                for area in landing_areas:
                    iou = self._bbox_iou(det_copy["bbox"], area["bbox"])
                    if iou > best_iou:
                        best_iou = iou
                        best = area
                if best is not None and best_iou > 0.3:
                    det_copy["landing_status"] = int(best.get("landing_status", -1))

            if class_name == "vehicle":
                best = None
                best_iou = 0.0
                for tracked in vehicles_with_motion:
                    iou = self._bbox_iou(det_copy["bbox"], tracked["bbox"])
                    if iou > best_iou:
                        best_iou = iou
                        best = tracked
                if best is not None and best_iou > 0.3:
                    det_copy["motion_status"] = int(best.get("motion_status", -1))

            merged.append(det_copy)

        return merged

    def build_competition_payload(
        self,
        results: Dict,
        frame_url: str,
        user_url: str,
        prediction_id: Optional[str] = None,
    ) -> Dict:
        decision = self.submission_guard.evaluate(
            frame_id=frame_url,
            predicted_count=len(results.get("detected_objects", [])),
        )
        if not decision.allowed:
            raise ValueError(f"Submission blocked by guard: {decision.reason}")

        return JSONHandler.create_output(
            frame_url=frame_url,
            user_url=user_url,
            prediction_id=prediction_id or str(uuid4()),
            detected_objects=results.get("detected_objects", []),
            detected_translations=results.get("detected_translations", {}),
            matched_references=results.get("matched_references", []),
        )

    def to_json(
        self,
        results: Dict,
        frame_url: str,
        user_url: str,
        prediction_id: Optional[str] = None,
    ) -> str:
        payload = self.build_competition_payload(
            results=results,
            frame_url=frame_url,
            user_url=user_url,
            prediction_id=prediction_id,
        )
        return json.dumps(payload, ensure_ascii=False)

    def get_statistics(self) -> Dict:
        return {
            "frame_count": self.frame_count,
            "task1_stats": {
                "motion_tracker": self.motion_tracker.get_track_statistics()
                if self.motion_tracker
                else {},
            },
            "task2_stats": self.gps_fusion.get_statistics() if self.gps_fusion else {},
            "task3_stats": self.zero_shot_tracker.get_statistics()
            if self.zero_shot_tracker
            else {},
            "submission_guard": self.submission_guard.get_statistics(),
        }

    def reset(self) -> None:
        self.frame_count = 0
        self.submission_guard.reset()
        if self.motion_tracker:
            self.motion_tracker.reset()
        if self.gps_fusion:
            self.gps_fusion.reset()
        if self.zero_shot_tracker:
            self.zero_shot_tracker.reset()
