"""
Task 1 object detector.

This module keeps competition class mapping explicit to prevent accidental
COCO-id assumptions.
"""

from typing import Dict, List, Optional

import cv2
import numpy as np

COMPETITION_CLASS_TO_ID = {
    "vehicle": 0,
    "person": 1,
    "UAP": 2,
    "UAI": 3,
}


def _normalize_label(label: str) -> str:
    return (
        label.strip()
        .lower()
        .replace("-", "")
        .replace("_", "")
        .replace(" ", "")
    )


class YOLODetector:
    """
    YOLO based detector with explicit class mapping.
    """

    def __init__(
        self,
        model_path: str = "yolo26n.pt",
        confidence_threshold: float = 0.5,
        iou_threshold: float = 0.5,
        device: str = "cuda",
        class_name_mapping: Optional[Dict[str, str]] = None,
        strict_competition_classes: bool = True,
    ):
        self.model_path = model_path
        self.conf_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.device = device
        self.strict_competition_classes = strict_competition_classes

        default_mapping = {
            "person": "person",
            "human": "person",
            "pedestrian": "person",
            "vehicle": "vehicle",
            "car": "vehicle",
            "bus": "vehicle",
            "truck": "vehicle",
            "train": "vehicle",
            "motorcycle": "vehicle",
            "bicycle": "vehicle",
            "scooter": "vehicle",
            "uap": "UAP",
            "uai": "UAI",
            "uapalani": "UAP",
            "uaialani": "UAI",
        }

        if class_name_mapping:
            for key, value in class_name_mapping.items():
                default_mapping[_normalize_label(key)] = value

        self.class_name_mapping = default_mapping
        self.model = self._load_model()

    def _load_model(self):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Ultralytics is required. Install with `pip install ultralytics`."
            ) from exc

        model = YOLO(self.model_path)
        model.to(self.device)
        return model

    def _resolve_model_label(self, class_id: int) -> str:
        names = getattr(self.model, "names", None)
        if isinstance(names, dict):
            return str(names.get(class_id, str(class_id)))
        if isinstance(names, list) and 0 <= class_id < len(names):
            return str(names[class_id])
        return str(class_id)

    def _map_to_competition_class(self, raw_label: str) -> Optional[str]:
        normalized = _normalize_label(raw_label)
        mapped = self.class_name_mapping.get(normalized)
        if mapped in COMPETITION_CLASS_TO_ID:
            return mapped
        return None

    def detect(self, image: np.ndarray, return_crops: bool = False) -> List[Dict]:
        results = self.model.predict(
            image,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )[0]

        detections: List[Dict] = []
        height, width = image.shape[:2]

        for box in results.boxes:
            raw_class_id = int(box.cls[0])
            raw_label = self._resolve_model_label(raw_class_id)
            mapped_class = self._map_to_competition_class(raw_label)

            if mapped_class is None and self.strict_competition_classes:
                continue

            if mapped_class is None:
                mapped_class = "unknown"

            confidence = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1 = float(max(0, min(x1, width)))
            y1 = float(max(0, min(y1, height)))
            x2 = float(max(0, min(x2, width)))
            y2 = float(max(0, min(y2, height)))

            detection = {
                "class": mapped_class,
                "class_id": raw_class_id,
                "competition_class_id": COMPETITION_CLASS_TO_ID.get(mapped_class, -1),
                "raw_label": raw_label,
                "confidence": confidence,
                "bbox": [x1, y1, x2, y2],
            }

            if return_crops:
                ix1, iy1, ix2, iy2 = map(int, [x1, y1, x2, y2])
                detection["crop"] = image[iy1:iy2, ix1:ix2]

            detections.append(detection)

        return detections

    @staticmethod
    def calculate_iou(bbox1: List[float], bbox2: List[float]) -> float:
        x1_min, y1_min, x1_max, y1_max = bbox1
        x2_min, y2_min, x2_max, y2_max = bbox2

        intersect_xmin = max(x1_min, x2_min)
        intersect_ymin = max(y1_min, y2_min)
        intersect_xmax = min(x1_max, x2_max)
        intersect_ymax = min(y1_max, y2_max)

        intersect_w = max(0, intersect_xmax - intersect_xmin)
        intersect_h = max(0, intersect_ymax - intersect_ymin)
        intersect_area = intersect_w * intersect_h

        bbox1_area = max(0, (x1_max - x1_min)) * max(0, (y1_max - y1_min))
        bbox2_area = max(0, (x2_max - x2_min)) * max(0, (y2_max - y2_min))
        union_area = bbox1_area + bbox2_area - intersect_area

        if union_area <= 0:
            return 0.0
        return float(intersect_area / union_area)

    @staticmethod
    def filter_by_confidence(
        detections: List[Dict], min_confidence: float = 0.7
    ) -> List[Dict]:
        return [det for det in detections if det["confidence"] >= min_confidence]

    @staticmethod
    def group_by_class(detections: List[Dict]) -> Dict[str, List[Dict]]:
        grouped: Dict[str, List[Dict]] = {}
        for det in detections:
            class_name = det["class"]
            if class_name not in grouped:
                grouped[class_name] = []
            grouped[class_name].append(det)
        return grouped

    @staticmethod
    def visualize_detections(
        image: np.ndarray, detections: List[Dict], show_confidence: bool = True
    ) -> np.ndarray:
        img_vis = image.copy()

        colors = {
            "person": (255, 0, 0),
            "vehicle": (0, 255, 0),
            "UAP": (0, 0, 255),
            "UAI": (255, 255, 0),
            "unknown": (128, 128, 128),
        }

        for det in detections:
            x1, y1, x2, y2 = map(int, det["bbox"])
            class_name = det["class"]
            confidence = det["confidence"]
            color = colors.get(class_name, (128, 128, 128))

            cv2.rectangle(img_vis, (x1, y1), (x2, y2), color, 2)
            label = (
                f"{class_name}: {confidence:.2f}" if show_confidence else class_name
            )
            cv2.putText(
                img_vis,
                label,
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2,
            )

        return img_vis
