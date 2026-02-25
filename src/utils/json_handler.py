"""
JSON helper backed by the central competition schema.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional

from .competition_schema import build_output_from_internal


class JSONHandler:
    @staticmethod
    def create_output(
        frame_url: str,
        user_url: str,
        detected_objects: List[Dict],
        detected_translations: Dict[str, float],
        matched_references: Optional[List[Dict]] = None,
        prediction_id: Optional[str] = None,
    ) -> Dict:
        return build_output_from_internal(
            frame_url=frame_url,
            user_url=user_url,
            prediction_id=prediction_id,
            detected_objects=detected_objects,
            detected_translations=detected_translations,
            matched_references=matched_references or [],
        )

    @staticmethod
    def save_to_file(data: Dict, filepath: str) -> None:
        with Path(filepath).open("w", encoding="utf-8") as file:
            json.dump(data, file, indent=2, ensure_ascii=False)

    @staticmethod
    def load_from_file(filepath: str) -> Dict:
        with Path(filepath).open("r", encoding="utf-8") as file:
            return json.load(file)

    @staticmethod
    def validate_output(data: Dict) -> bool:
        required_fields = {
            "id",
            "user",
            "frame",
            "detected_objects",
            "detected_translations",
            "detected_undefined_objects",
        }
        if not required_fields.issubset(set(data.keys())):
            return False

        translations = data.get("detected_translations", {})
        if not {"translation_x", "translation_y", "translation_z"}.issubset(
            set(translations.keys())
        ):
            return False

        if not isinstance(data.get("detected_objects"), list):
            return False
        if not isinstance(data.get("detected_undefined_objects"), list):
            return False

        for detection in data["detected_objects"]:
            required_detection = {
                "cls",
                "landing_status",
                "motion_status",
                "top_left_x",
                "top_left_y",
                "bottom_right_x",
                "bottom_right_y",
            }
            if not required_detection.issubset(set(detection.keys())):
                return False

        return True
