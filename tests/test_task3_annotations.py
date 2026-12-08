import json

import pytest

from cv_final_project.video.annotations import apply_reviews, frame_at, normalized, proposal


def answer(**changes):
    fields = dict(outcome="failure", confidence="high", evidence="Missed the bowl", onset=1.15)
    return {**fields, **changes}


def test_frame_conversion_and_invalid_claims():
    assert frame_at(1.15) == 23
    assert frame_at(1.151) == 24
    assert frame_at(26) == 520
    assert normalized(answer(outcome="success", onset=None))["onset_frame"] is None
    for value in (-1, 26.01, float("nan"), True):
        with pytest.raises(ValueError):
            frame_at(value)
    with pytest.raises(ValueError):
        normalized(answer(outcome="success"))


def test_pending_and_invalid_responses_remain_unresolved(tmp_path):
    folder = tmp_path / "responses"
    folder.mkdir()
    row = dict(episode_id="task3/scene-0001/attempt-0")
    path = folder / "scene-0001-attempt-0.json"
    with pytest.raises(ValueError, match="no attempt"):
        proposal(tmp_path, row)
    path.with_suffix(".pending").touch()
    assert proposal(tmp_path, row)["onset_frame"] is None
    path.write_text(json.dumps({"response": {"usage": {"cost": .01}, "choices": []}}))
    result = proposal(tmp_path, row)
    assert result["onset"] is None and result["cost"] == .01


def test_review_by_id_retains_model_and_rejects_conflicts(tmp_path):
    row = dict(id="scene-0001-attempt-0", video_sha256="hash", **normalized(answer(onset=None)))
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    first.write_text(json.dumps([dict(id=row["id"], video="../old/gallery.mp4",
                                      review=dict(decision="correct", frame=42, onset=2.1))]))
    updated = apply_reviews([row], [first])[0]
    assert updated["source"] == "human" and updated["onset_frame"] == 42
    assert updated["gemini"]["onset"] is None and row["onset"] is None
    second.write_text(json.dumps([dict(id=row["id"], review=dict(decision="ambiguous"))]))
    with pytest.raises(ValueError, match="conflicting"):
        apply_reviews([row], [first, second])
    assert apply_reviews([row], [second])[0]["onset"] is None


def test_missing_evidence_preserves_unresolved_model_outcome():
    result = normalized(answer(outcome="success", evidence=None, onset=None))
    assert result["outcome"] == "success"
    assert result["onset_frame"] is None
