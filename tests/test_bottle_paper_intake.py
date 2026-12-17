"""Pure metadata fixtures for the withheld-release role gates."""

from copy import deepcopy

import pytest

from cv_final_project.bottle_paper_intake import (
    bind_development_samples,
    canonical_sha256,
    check_candidate,
)


def fixture():
    episode = dict(episode_id="development-1", split="validation", ends=[15, 25])
    index = dict(plan_sha256="plan", episodes=[episode])
    intake = dict(schema_version=1, role="development", labels_sha256="labels",
                  plan_sha256="plan", index_sha256="index", samples=[
                      dict(episode="development-1", split="validation", start=0, end=15)])
    return intake, index, "labels", "plan", "index"


def test_intake_accepts_only_exact_registered_development_sample():
    keys = bind_development_samples(*fixture())
    assert list(keys) == ["development-1"]


@pytest.mark.parametrize("role", ["fresh_assessment", "old_test", "mixed", None])
def test_non_development_role_rejects_before_reading_index(role):
    items = fixture()
    items[0]["role"] = role
    with pytest.raises(ValueError, match="only supported"):
        bind_development_samples(items[0], None, *items[2:])


@pytest.mark.parametrize("change, pattern", [
    ({"episode": "unknown"}, "unregistered"),
    ({"split": "test"}, "sample split"),
    ({"split": "train"}, "sample split"),
    ({"end": 16}, "causal endpoint"),
    ({"start": True}, "causal endpoint"),
    ({"start": -1, "end": 14}, "causal endpoint"),
    ({"video_path": "unsafe"}, "sample fields"),
])
def test_bad_sample_rejected(change, pattern):
    items = fixture()
    items[0]["samples"][0].update(change)
    with pytest.raises(ValueError, match=pattern):
        bind_development_samples(*items)


def test_rejects_duplicate_and_mismatched_artifacts():
    items = fixture()
    items[0]["samples"].append(deepcopy(items[0]["samples"][0]))
    with pytest.raises(ValueError, match="duplicate"):
        bind_development_samples(*items)
    items = fixture()
    items[0]["plan_sha256"] = "wrong"
    with pytest.raises(ValueError, match="identity"):
        bind_development_samples(*items)


def test_candidate_cannot_enable_release_and_digest_is_canonical():
    release = dict(fresh="withheld", old_test="sealed", authorization=None)
    candidate = dict(schema_version=1, status="prerelease_candidate",
                     qualification_role="development", release=release)
    check_candidate(candidate)
    assert canonical_sha256(candidate) == canonical_sha256(dict(reversed(list(candidate.items()))))
    release["fresh"] = "approved"
    with pytest.raises(ValueError, match="unreleased"):
        check_candidate(candidate)


@pytest.mark.parametrize("episode", [
    {"episode_id": "unavailable", "split": "test", "ends": [15]},
    {"episode_id": "development-1", "split": "validation", "ends": [15]},
])
def test_development_envelope_cannot_hide_a_mixed_or_duplicate_register(episode):
    items = fixture()
    items[1]["episodes"].append(episode)
    with pytest.raises(ValueError, match="pooled episode"):
        bind_development_samples(*items)
