from pathlib import Path
from types import SimpleNamespace

import pytest

from cv_final_project.video import collection_parallel as parallel
from cv_final_project.video.collection import write_json


def test_completed_tasks_are_skipped_and_other_commit_is_rejected(tmp_path):
    plan = SimpleNamespace(task_ids=[0, 1, 2], sha256="plan")
    task = tmp_path / "task-00"
    task.mkdir()
    identity = task / "identity.json"
    write_json(identity, {"plan_sha256": "plan", "git_commit": "commit"})
    write_json(task / "task-report.json", {"task_id": 0, "plan_sha256": "plan", "complete": True})

    assert parallel._pending_tasks(tmp_path, plan, "commit") == [1, 2]
    write_json(identity, {"plan_sha256": "plan", "git_commit": "other"})
    with pytest.raises(RuntimeError, match="another plan or commit"):
        parallel._pending_tasks(tmp_path, plan, "commit")


def test_dispatcher_uses_exclusive_lease(tmp_path):
    lock = tmp_path / "dispatch.lock"
    with parallel._lease(lock):
        with pytest.raises(RuntimeError, match="lease already held"):
            with parallel._lease(lock):
                pass
    with parallel._lease(lock):
        pass


@pytest.mark.parametrize("first_exit", [0, 7])
def test_runs_each_gpu_in_order_and_stops_dispatch_after_failure(tmp_path, monkeypatch, first_exit):
    calls = []
    output = tmp_path / "collection"
    output.mkdir()
    (output / "task-01").mkdir()
    plan_path = tmp_path / "plan.json"
    logs = tmp_path / "logs"
    logs.mkdir()

    class Worker:
        def __init__(self, command, **kwargs):
            task = int(command[command.index("--task-id") + 1])
            index = kwargs["env"]["CUDA_VISIBLE_DEVICES"]
            calls.append((index, task, "--resume" in command))
            assert kwargs["start_new_session"]
            assert len(kwargs["pass_fds"]) == 2
            assert Path(kwargs["stdout"].name).parent == logs
            self.pid = 1000 + task
            self.code = first_exit if task == 0 else 0

        def poll(self):
            return self.code

    monkeypatch.setattr(parallel.subprocess, "Popen", Worker)
    monkeypatch.setattr(parallel.time, "sleep", lambda seconds: None)
    with (tmp_path / "gpu0.lock").open("w") as gpu0, (tmp_path / "gpu2.lock").open("w") as gpu2:
        failed = parallel._collect(
            output, plan_path, {0: [0, 2], 2: [1, 3]},
            {0: ({"CUDA_VISIBLE_DEVICES": "0"}, gpu0), 2: ({"CUDA_VISIBLE_DEVICES": "2"}, gpu2)},
            output_lease=99, run=logs,
        )
        assert gpu0.closed and gpu2.closed

    if first_exit:
        assert failed == [0]
        assert calls == [("0", 0, False), ("2", 1, True)]
    else:
        assert failed == []
        assert calls == [("0", 0, False), ("2", 1, True), ("0", 2, False), ("2", 3, False)]
