import numpy as np

from src.task2_odometry.gps_fusion import GPSVOFusion


class StubVO:
    def __init__(self):
        self.position = np.zeros(3, dtype=np.float64)
        self.velocity = np.zeros(3, dtype=np.float64)
        self.calls = 0

    def calibrate(self, frame, reference_translation):
        self.position = np.array(reference_translation, dtype=np.float64)
        return True

    def estimate(self, frame, use_calibration=True):
        self.calls += 1
        self.position = self.position + np.array([0.1, 0.0, 0.0], dtype=np.float64)
        self.velocity = np.array([0.1, 0.0, 0.0], dtype=np.float64)
        return tuple(self.position)

    def set_position(self, position):
        self.position = np.array(position, dtype=np.float64)

    def get_statistics(self):
        return {"calls": self.calls}

    def reset(self):
        self.position = np.zeros(3, dtype=np.float64)
        self.velocity = np.zeros(3, dtype=np.float64)
        self.calls = 0


def test_gps_vo_fusion_transition():
    vo = StubVO()
    fusion = GPSVOFusion(vo_system=vo, transition_window=3)
    frame = np.zeros((32, 32), dtype=np.uint8)

    pos_h1 = fusion.process_frame(frame, gps_health=1, reference_translation=(1.0, 0.0, 0.0))
    pos_h0 = fusion.process_frame(frame, gps_health=0, reference_translation=(0.0, 0.0, 0.0))

    assert isinstance(pos_h1, tuple)
    assert isinstance(pos_h0, tuple)
    assert fusion.get_statistics()["health_changes"] >= 1
