"""The prerelease verifier only reads named development evidence."""

import hashlib
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from cv_final_project.bottle_paper_preflight import DevelopmentFiles, match_archive, verify_f1


def test_pin_binds_expected_bytes_and_rejects_path_escape(tmp_path):
    released = tmp_path / "development.json"
    released.write_text("{}")
    digest = hashlib.sha256(b"{}").hexdigest()
    files = DevelopmentFiles(tmp_path)
    assert files.read(Path(released.name), digest) == {}
    with pytest.raises(ValueError, match="identity mismatch"):
        files.pin(Path(released.name), "0" * 64)
    with pytest.raises(ValueError, match="relative"):
        files.pin(Path("../quarantined.json"))
    link = tmp_path / "link.json"
    link.symlink_to(released)
    with pytest.raises(ValueError, match="symlink"):
        files.pin(Path(link.name))


def test_archive_requires_ordered_key_parity_and_valid_probabilities():
    meta = {"row": np.array([1, 3, 4]), "scene": np.array([23, 23, 31]), "target": np.arange(3)}
    match_archive(meta, meta)
    with pytest.raises(AssertionError):
        match_archive(dict(meta, row=np.array([1, 4, 3])), meta)
    assert verify_f1(np.eye(3), meta["target"], 1) == 1
    with pytest.raises(AssertionError):
        verify_f1(np.eye(3) / 2, meta["target"], 1)
