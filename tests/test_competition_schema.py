from src.utils.competition_schema import build_output_from_internal


def test_build_output_from_internal_schema_keys():
    payload = build_output_from_internal(
        frame_url="frame/1",
        user_url="team/alpha",
        prediction_id="pred-1",
        detected_objects=[
            {
                "class": "person",
                "competition_class_id": 1,
                "bbox": [1, 2, 11, 12],
                "landing_status": -1,
                "motion_status": -1,
            },
            {
                "class": "vehicle",
                "competition_class_id": 0,
                "bbox": [10, 20, 30, 40],
                "landing_status": -1,
                "motion_status": 1,
            },
        ],
        detected_translations={"x": 1.2, "y": 3.4, "z": 5.6},
        matched_references=[{"reference_id": "ref_01", "bbox": [5, 5, 25, 25]}],
    )

    assert set(payload.keys()) == {
        "id",
        "user",
        "frame",
        "detected_objects",
        "detected_translations",
        "detected_undefined_objects",
    }
    assert payload["detected_objects"][0]["cls"] == "1"
    assert payload["detected_translations"]["translation_x"] == 1.2
    assert payload["detected_undefined_objects"][0]["object_id"] == "ref_01"
