"""
Landing status checker for UAP/UAI.

Rule encoding is intentionally deterministic and conservative:
- landing area must be fully inside frame for "suitable"
- any overlap with occupied objects means "not suitable"
- perspective ambiguity falls back to "not suitable"
"""

from typing import Dict, Iterable, List, Optional, Tuple


class LandingStatusChecker:
    def __init__(
        self,
        iou_threshold: float = 0.001,
        edge_tolerance_px: int = 2,
        perspective_y_ratio: float = 0.12,
        perspective_x_overlap_ratio: float = 0.2,
    ):
        self.iou_threshold = iou_threshold
        self.edge_tolerance_px = edge_tolerance_px
        self.perspective_y_ratio = perspective_y_ratio
        self.perspective_x_overlap_ratio = perspective_x_overlap_ratio

    @staticmethod
    def _intersection_area(bbox1: List[float], bbox2: List[float]) -> float:
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2
        intersect_xmin = max(x1_min, x2_min)
        intersect_ymin = max(y1_min, y2_min)
        intersect_xmax = min(x1_max, x2_max)
        intersect_ymax = min(y1_max, y2_max)
        intersect_w = max(0.0, intersect_xmax - intersect_xmin)
        intersect_h = max(0.0, intersect_ymax - intersect_ymin)
        return intersect_w * intersect_h

    @staticmethod
    def _bbox_area(bbox: List[float]) -> float:
        return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])

    def _iou(self, bbox1: List[float], bbox2: List[float]) -> float:
        intersection = self._intersection_area(bbox1, bbox2)
        union = self._bbox_area(bbox1) + self._bbox_area(bbox2) - intersection
        if union <= 0.0:
            return 0.0
        return float(intersection / union)

    def _is_fully_in_frame(
        self, bbox: List[float], image_shape: Tuple[int, int]
    ) -> bool:
        height, width = image_shape
        x1, y1, x2, y2 = bbox
        tol = float(self.edge_tolerance_px)
        return (
            x1 >= tol
            and y1 >= tol
            and x2 <= (width - tol)
            and y2 <= (height - tol)
            and x2 > x1
            and y2 > y1
        )

    def _overlap_conflict(self, area_bbox: List[float], other_bbox: List[float]) -> bool:
        if self._intersection_area(area_bbox, other_bbox) <= 0.0:
            return False
        return self._iou(area_bbox, other_bbox) >= self.iou_threshold

    def _perspective_conflict(
        self, area_bbox: List[float], occupancy_boxes: Iterable[List[float]]
    ) -> bool:
        ax1, ay1, ax2, ay2 = area_bbox
        area_w = max(1.0, ax2 - ax1)
        area_h = max(1.0, ay2 - ay1)
        area_center_y = (ay1 + ay2) / 2.0

        for bbox in occupancy_boxes:
            bx1, by1, bx2, by2 = bbox
            overlap_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
            b_w = max(1.0, bx2 - bx1)
            x_overlap_ratio = overlap_w / min(area_w, b_w)
            obj_center_y = (by1 + by2) / 2.0
            y_distance = abs(obj_center_y - area_center_y)

            if (
                x_overlap_ratio >= self.perspective_x_overlap_ratio
                and y_distance <= area_h * self.perspective_y_ratio
            ):
                return True

        return False

    def check_landing_status(
        self,
        landing_area: Dict,
        all_detections: List[Dict],
        image_shape: Tuple[int, int],
        unknown_regions: Optional[List[List[float]]] = None,
    ) -> int:
        area_bbox = landing_area["bbox"]
        if not self._is_fully_in_frame(area_bbox, image_shape):
            return 0

        occupancy_boxes: List[List[float]] = []

        for detection in all_detections:
            if detection is landing_area:
                continue
            if detection.get("class") in {"UAP", "UAI"}:
                continue
            bbox = detection.get("bbox")
            if bbox is None:
                continue
            occupancy_boxes.append(bbox)
            if self._overlap_conflict(area_bbox, bbox):
                return 0

        if unknown_regions:
            for bbox in unknown_regions:
                occupancy_boxes.append(bbox)
                if self._overlap_conflict(area_bbox, bbox):
                    return 0

        if self._perspective_conflict(area_bbox, occupancy_boxes):
            return 0

        return 1

    def process_all_landing_areas(
        self,
        detections: List[Dict],
        image_shape: Tuple[int, int],
        unknown_regions: Optional[List[List[float]]] = None,
    ) -> List[Dict]:
        landing_areas = [
            det for det in detections if det.get("class") in {"UAP", "UAI"}
        ]

        results: List[Dict] = []
        for area in landing_areas:
            area_with_status = area.copy()
            area_with_status["landing_status"] = self.check_landing_status(
                landing_area=area,
                all_detections=detections,
                image_shape=image_shape,
                unknown_regions=unknown_regions,
            )
            results.append(area_with_status)

        return results

    @staticmethod
    def get_statistics(landing_areas: List[Dict]) -> Dict[str, float]:
        suitable = sum(1 for area in landing_areas if area.get("landing_status") == 1)
        unsuitable = sum(1 for area in landing_areas if area.get("landing_status") == 0)
        total = len(landing_areas)
        return {
            "total_areas": total,
            "suitable": suitable,
            "unsuitable": unsuitable,
            "suitable_ratio": (suitable / total) if total else 0.0,
        }
