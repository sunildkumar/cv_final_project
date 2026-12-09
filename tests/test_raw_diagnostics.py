import json

import numpy as np
import pytest

from cv_final_project.raw_diagnostics import compare, support


def test_support_includes_final_target_and_excludes_later_observations(tmp_path):
    row = dict(episode_id="e", scene_id=140, split="val", scene_sha256="s", frames=96,
               fps=20, video_sha256="v", first_success_frame=None, revision="r", clip_frames=16, stride=16,
               shape=[6, 2048, 1024], grid=[8, 16, 16], order="time,row,column", dtype="float16")
    raw, pooled, labels = (tmp_path / k for k in ("raw", "pooled", "labels"))
    raw.write_text(json.dumps(row))
    pooled.write_text(json.dumps(row))
    labels.write_text(json.dumps(dict(row, onset=1.55)))
    result = support(raw, pooled, labels, "val")
    assert result["e", 15]["before"]
    assert result["e", 31] == dict(scene=140, valid=True, before=False, label=1)
    assert not result["e", 47]["valid"]
    assert ("e", 95) not in result
    raw.write_text(json.dumps(dict(row, video_sha256="other")))
    with pytest.raises(ValueError, match="identity"):
        support(raw, pooled, labels, "val")


def test_paired_scene_ap_uses_ties_and_same_draws():
    expected = {i: dict(valid=True, before=True, scene=i//2, label=i%2) for i in range(6)}
    tied = dict.fromkeys(expected, .5)
    perfect = {i: float(i%2) for i in expected}
    result = compare(expected, dict(pooled=tied, raw=perfect, aux=perfect))["pre"]
    np.testing.assert_allclose(result["differences"]["raw_minus_pooled"]["interval"], [.5, .5])
    assert result["differences"]["aux_minus_raw"]["value"] == 0


def test_score_audit_reconstructs_episode_balancing_and_rejects_misalignment(tmp_path):
    import csv
    from cv_final_project.raw_diagnostics import read_scores

    expected = {("a", 15): dict(valid=True, before=True, label=1),
                ("a", 31): dict(valid=True, before=False, label=1),
                ("b", 15): dict(valid=True, before=True, label=0),
                ("b", 31): dict(valid=False, before=True, label=0)}
    rows = [dict(episode_id=e, cutoff_frame=t, index=t//16, pair=r["valid"], **r,
                 score=.5, bce=np.log(2), weighted_bce=w*np.log(2))
            for ((e, t), r), w in zip(expected.items(), [.75, .75, 1.5, 0], strict=True)]
    path = tmp_path / "scores.csv"

    def write():
        with path.open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    write()
    _, metrics = read_scores(path, expected)
    assert metrics["ap"] == pytest.approx(2/3)
    assert metrics["preonset_ap"] == .5
    assert metrics["active_windows"] == 4
    rows[-1]["pair"] = True
    write()
    with pytest.raises(ValueError, match="pair mismatch"):
        read_scores(path, expected)
