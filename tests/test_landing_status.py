from src.task1_detection.landing_status import LandingStatusChecker


def test_landing_status_requires_full_frame_and_empty_area():
    checker = LandingStatusChecker(edge_tolerance_px=0)
    image_shape = (100, 100)

    landing = {"class": "UAP", "bbox": [10, 10, 90, 90]}
    person_inside = {"class": "person", "bbox": [20, 20, 30, 30]}

    status_blocked = checker.check_landing_status(
        landing_area=landing,
        all_detections=[landing, person_inside],
        image_shape=image_shape,
    )
    assert status_blocked == 0

    clean_status = checker.check_landing_status(
        landing_area=landing,
        all_detections=[landing],
        image_shape=image_shape,
    )
    assert clean_status == 1
