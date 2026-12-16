import json

import pytest

pytest.importorskip("torch")

from cv_final_project.bottle_paper_receipt import finalize, require_resume, write_once


def test_one_time_receipt_rejects_restart_and_duplicate_finalization(tmp_path):
    identity = {"candidate": "a", "input": "b"}
    write_once(tmp_path / "started.json", identity)
    with pytest.raises(FileExistsError):
        write_once(tmp_path / "started.json", identity)
    require_resume(tmp_path, identity)
    finalize(tmp_path, identity, {"contrast": 0})
    with pytest.raises(ValueError, match="already finalized"):
        finalize(tmp_path, identity, {"contrast": 1})


def test_one_time_receipt_rejects_drift_and_corrupt_state(tmp_path):
    identity = {"candidate": "a", "protocol": "b", "archive": "c"}
    started = tmp_path / "started.json"
    with pytest.raises(ValueError, match="missing"):
        require_resume(tmp_path, identity)
    write_once(started, identity)
    for key in identity:
        with pytest.raises(ValueError, match="identity differs"):
            require_resume(tmp_path, dict(identity, **{key: "changed"}))
    payload = json.loads(started.read_text())
    payload["payload"]["archive"] = "altered"
    started.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="corrupt"):
        require_resume(tmp_path, identity)
