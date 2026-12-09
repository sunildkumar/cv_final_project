import numpy as np

from cv_final_project.horizon_curves import bootstrap_ap, contrasts, interval


def test_weighted_ap_groups_ties_and_skips_only_undefined_draws():
    result = bootstrap_ap(np.array([1, 0, 0]), np.array([.5, .5, .2]), np.array([0, 1, 1]),
                          np.array([[1, 1], [2, 1], [0, 2], [1, 0]]))
    np.testing.assert_allclose(result, [.5, 2/3, np.nan, 1])
    assert interval(result)["valid_draws"] == 2


def test_zero_horizon_omits_auxiliary_pairs():
    assert all(not name.endswith("-1") for pair in contrasts(0) for name in pair)
    assert ("vjepa-gru-1", "vjepa-gru-0") in contrasts(64)


def test_selection_uses_validation_and_preonset_excludes_onset(tmp_path):
    import json

    from cv_final_project.horizon_curves import CONTROLS, HEADS, analyze

    labels = tmp_path / "labels.jsonl"
    labels.write_text(json.dumps(dict(episode_id="scene/a", onset=1.55))+"\n")
    names = [*CONTROLS[1:], *(f"vjepa-{m}-{w}" for m in HEADS for w in (0, 1))]
    for name in names:
        fit = tmp_path / "h16" / name
        fit.mkdir(parents=True)
        (fit / "metrics.json").write_text(json.dumps(dict(ap=.8 if name == "vjepa-gru-1" else .7)))
        test = fit.with_name(name+"-test")
        test.mkdir()
        (test / "predictions.csv").write_text(
            "episode_id,cutoff_frame,label,score,clock_score\n"
            "scene/a,15,1,.5,.5\nscene/a,31,1,.5,.5\nscene/b,15,0,.5,.5\n")
        (test / "metrics.json").write_text(json.dumps(dict(
            ap=2/3, clock_ap=2/3, preonset_ap=.5, clock_preonset_ap=.5)))
    result = analyze(tmp_path, labels, horizons=[16], draws=10)[16]
    assert result["overall"]["windows"] == 3
    assert result["pre"]["windows"] == 2
    assert result["pre"]["winner"] == "vjepa-gru-1"
    assert result["pre"]["selected_minus"]["clock"]["value"] == 0
