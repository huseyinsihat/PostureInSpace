from src.utils.submission_guard import FrameSubmissionGuard


def test_submission_guard_blocks_duplicate_and_limit():
    guard = FrameSubmissionGuard(max_predictions_per_frame=2)
    decision_ok = guard.evaluate(frame_id="frame/1", predicted_count=2)
    assert decision_ok.allowed

    decision_duplicate = guard.evaluate(frame_id="frame/1", predicted_count=1)
    assert not decision_duplicate.allowed
    assert decision_duplicate.reason == "duplicate_frame_submission"

    decision_limit = guard.evaluate(frame_id="frame/2", predicted_count=5)
    assert not decision_limit.allowed
    assert decision_limit.reason == "per_frame_limit_exceeded"
