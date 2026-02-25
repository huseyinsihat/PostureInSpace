"""
Central competition I/O schema.

All outgoing payloads must be produced through this module to guarantee
consistency with the technical specification.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from uuid import uuid4


CLASS_NAME_TO_CLS = {
    "vehicle": 0,
    "person": 1,
    "UAP": 2,
    "UAI": 3,
}


def _clamp_to_int_bbox(bbox: List[float]) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


@dataclass
class DetectedObject:
    cls: int
    top_left_x: int
    top_left_y: int
    bottom_right_x: int
    bottom_right_y: int
    landing_status: int = -1
    motion_status: int = -1

    def to_dict(self) -> Dict:
        return {
            "cls": str(self.cls),
            "landing_status": str(self.landing_status),
            "motion_status": str(self.motion_status),
            "top_left_x": self.top_left_x,
            "top_left_y": self.top_left_y,
            "bottom_right_x": self.bottom_right_x,
            "bottom_right_y": self.bottom_right_y,
        }

    @staticmethod
    def from_detection(detection: Dict) -> "DetectedObject":
        class_name = detection.get("class")
        cls = int(detection.get("competition_class_id", CLASS_NAME_TO_CLS.get(class_name, -1)))
        if cls < 0:
            raise ValueError(f"Unsupported class for competition output: {class_name}")

        bbox = detection.get("bbox")
        if bbox is None or len(bbox) != 4:
            raise ValueError("Detection bbox must be 4-length list.")

        x1, y1, x2, y2 = _clamp_to_int_bbox(bbox)
        landing_status = int(detection.get("landing_status", -1))
        motion_status = int(detection.get("motion_status", -1))

        return DetectedObject(
            cls=cls,
            landing_status=landing_status,
            motion_status=motion_status,
            top_left_x=x1,
            top_left_y=y1,
            bottom_right_x=x2,
            bottom_right_y=y2,
        )


@dataclass
class DetectedTranslation:
    translation_x: float
    translation_y: float
    translation_z: float

    def to_dict(self) -> Dict:
        return {
            "translation_x": float(self.translation_x),
            "translation_y": float(self.translation_y),
            "translation_z": float(self.translation_z),
        }


@dataclass
class DetectedUndefinedObject:
    object_id: str
    top_left_x: int
    top_left_y: int
    bottom_right_x: int
    bottom_right_y: int

    def to_dict(self) -> Dict:
        return {
            "object_id": self.object_id,
            "top_left_x": self.top_left_x,
            "top_left_y": self.top_left_y,
            "bottom_right_x": self.bottom_right_x,
            "bottom_right_y": self.bottom_right_y,
        }

    @staticmethod
    def from_match(match: Dict) -> Optional["DetectedUndefinedObject"]:
        bbox = match.get("bbox")
        if bbox is None:
            return None
        if len(bbox) != 4:
            return None
        x1, y1, x2, y2 = _clamp_to_int_bbox(bbox)
        return DetectedUndefinedObject(
            object_id=str(match.get("reference_id", "unknown_ref")),
            top_left_x=x1,
            top_left_y=y1,
            bottom_right_x=x2,
            bottom_right_y=y2,
        )


@dataclass
class CompetitionOutput:
    frame: str
    user: str
    id: str = field(default_factory=lambda: str(uuid4()))
    detected_objects: List[DetectedObject] = field(default_factory=list)
    detected_translations: DetectedTranslation = field(
        default_factory=lambda: DetectedTranslation(0.0, 0.0, 0.0)
    )
    detected_undefined_objects: List[DetectedUndefinedObject] = field(default_factory=list)

    def to_dict(self) -> Dict:
        payload = {
            "id": self.id,
            "user": self.user,
            "frame": self.frame,
            "detected_objects": [obj.to_dict() for obj in self.detected_objects],
            "detected_translations": self.detected_translations.to_dict(),
            "detected_undefined_objects": [
                obj.to_dict() for obj in self.detected_undefined_objects
            ],
        }
        self.validate(payload)
        return payload

    @staticmethod
    def validate(payload: Dict) -> None:
        required = {
            "id",
            "user",
            "frame",
            "detected_objects",
            "detected_translations",
            "detected_undefined_objects",
        }
        missing = required.difference(payload.keys())
        if missing:
            raise ValueError(f"Missing required payload fields: {sorted(missing)}")

        if not isinstance(payload["detected_objects"], list):
            raise ValueError("detected_objects must be a list.")
        if not isinstance(payload["detected_undefined_objects"], list):
            raise ValueError("detected_undefined_objects must be a list.")

        trans = payload["detected_translations"]
        for key in ("translation_x", "translation_y", "translation_z"):
            if key not in trans:
                raise ValueError(f"Missing translation field: {key}")


def build_output_from_internal(
    frame_url: str,
    user_url: str,
    prediction_id: Optional[str],
    detected_objects: List[Dict],
    detected_translations: Dict[str, float],
    matched_references: Optional[List[Dict]] = None,
) -> Dict:
    output = CompetitionOutput(
        id=prediction_id or str(uuid4()),
        user=user_url,
        frame=frame_url,
        detected_objects=[DetectedObject.from_detection(item) for item in detected_objects],
        detected_translations=DetectedTranslation(
            translation_x=float(detected_translations.get("x", 0.0)),
            translation_y=float(detected_translations.get("y", 0.0)),
            translation_z=float(detected_translations.get("z", 0.0)),
        ),
        detected_undefined_objects=[],
    )

    for match in matched_references or []:
        undefined_object = DetectedUndefinedObject.from_match(match)
        if undefined_object is not None:
            output.detected_undefined_objects.append(undefined_object)

    return output.to_dict()
