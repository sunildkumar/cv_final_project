"""Bounded, resumable LIBERO collection and portable video releases.

Simulator/policy imports live in collection_runtime, keeping this module CPU-only.
"""

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import time

import av
import numpy as np

from .data import Episode, WindowConfig, read_manifest, write_manifest
from .server import write_rgb_video


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def _valid_repo_id(value):
    return not (not isinstance(value, str) or len(value.split("/")) != 2
                or any(not p or p in (".", "..") or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for c in p)
                       for p in value.split("/")))


@dataclass(frozen=True)
class CollectionPlan:
    schema_version: int
    suite: str
    task_ids: list[int]
    episodes_per_task: int
    natural_attempts_per_task: int
    max_attempts_per_task: int
    min_failures_per_task: int
    min_successes_per_task: int
    max_steps: int
    fps: int
    seed: int
    policy_id: str
    policy_revision: str
    assets_revision: str
    repo_id: str
    public: bool
    noise_std: float
    intervention_start_fraction: float

    def __post_init__(self):
        if self.schema_version != 1 or self.suite != "libero_10":
            raise ValueError("this collection contract requires schema 1 and libero_10")
        if (not self.task_ids or len(set(self.task_ids)) != len(self.task_ids)
                or any(type(i) is not int or not 0 <= i < 10 for i in self.task_ids)):
            raise ValueError("task_ids must be distinct LIBERO-10 indices")
        for key in ("episodes_per_task", "natural_attempts_per_task", "max_attempts_per_task",
                    "min_failures_per_task", "min_successes_per_task", "max_steps", "fps"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.seed) is not int or not 0 <= self.seed < 2**31 - 10 * self.max_attempts_per_task:
            raise ValueError("seed is outside supported range")
        if not self.min_failures_per_task + self.min_successes_per_task <= self.episodes_per_task:
            raise ValueError("outcome quotas exceed release size")
        if not self.natural_attempts_per_task <= self.episodes_per_task <= self.max_attempts_per_task:
            raise ValueError("require natural attempts <= release size <= attempt budget")
        for key in ("policy_revision", "assets_revision"):
            value = getattr(self, key)
            if not isinstance(value, str) or len(value) != 40 or any(c not in "0123456789abcdef" for c in value):
                raise ValueError(f"{key} must be an immutable 40-character commit")
        if not isinstance(self.policy_id, str) or len(self.policy_id.split("/")) != 2:
            raise ValueError("policy_id needs owner/name")
        if not _valid_repo_id(self.repo_id):
            raise ValueError("repo_id needs a valid owner/name")
        if type(self.public) is not bool:
            raise ValueError("public must be boolean")
        if (not math.isfinite(self.noise_std) or self.noise_std <= 0
                or not math.isfinite(self.intervention_start_fraction)
                or not 0 < self.intervention_start_fraction < 1):
            raise ValueError("invalid intervention settings")

    @classmethod
    def read(cls, path):
        return cls(**json.loads(Path(path).read_text()))

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


def select_episodes(records, plan):
    """Fixed quota selection; all attempts remain in the collection ledger."""
    failures = [r for r in records if not r["ever_success"]]
    successes = [r for r in records if r["ever_success"]]
    if (len(records) < plan.episodes_per_task or len(failures) < plan.min_failures_per_task
            or len(successes) < plan.min_successes_per_task):
        return None
    required = {r["episode_id"] for r in failures[:plan.min_failures_per_task]
                + successes[:plan.min_successes_per_task]}
    for r in records:
        if len(required) == plan.episodes_per_task:
            break
        required.add(r["episode_id"])
    return [r for r in records if r["episode_id"] in required]


def intervention(plan, attempt, records):
    if attempt < plan.natural_attempts_per_task:
        return "none"
    if sum(not r["ever_success"] for r in records) >= plan.min_failures_per_task:
        return "none"
    # Alternate two declared interventions. No induced attempt is assumed to fail.
    return "action_noise" if (attempt - plan.natural_attempts_per_task) % 2 == 0 else "hold_open"


def perturb_action(action, *, mode, step, start_step, noise_std, rng, preserve_gripper=False):
    action = np.array(action, dtype=np.float32, copy=True)
    if action.shape != (1, 7) or not np.isfinite(action).all():
        raise ValueError("LIBERO actions must be finite [1,7]")
    if mode not in ("none", "action_noise", "hold_open"):
        raise ValueError("unknown intervention")
    if mode != "none" and step >= start_step:
        if mode == "action_noise":
            action[:, :6] += rng.normal(0, noise_std, (1, 6))
        else:
            action[:, :6] = 0
            action[:, 6] = -1  # pinned LIBERO relative-action gripper: open
        if preserve_gripper and mode == "action_noise":
            action[:, :6] = np.clip(action[:, :6], -1, 1)
        else:
            action = np.clip(action, -1, 1)
    return action


def validate_video(path, expected_frames, fps):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if not math.isclose(float(stream.average_rate), fps):
            raise ValueError("encoded video FPS mismatch")
        count = 0
        for frame in container.decode(stream):
            if frame.pts is None or abs(float(frame.pts * frame.time_base) - count / fps) > 1e-4:
                raise ValueError("encoded frame timestamps are not aligned")
            count += 1
    if count != expected_frames:
        raise ValueError("encoded video frame count mismatch")


def save_episode(directory, result, identity, plan):
    """Commit a complete receipt only after video and transition checks pass."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    frames = np.asarray(result["frames"])
    success = np.asarray(result["success"])
    actions = np.asarray(result["actions"], dtype=np.float32)
    proposed = np.asarray(result["proposed_actions"], dtype=np.float32)
    n = len(actions)
    if (n < 1 or frames.ndim != 4 or frames.shape[0] != n + 1 or frames.shape[-1] != 3
            or frames.dtype != np.uint8 or actions.shape != (n, 7) or proposed.shape != actions.shape
            or success.shape != (n,) or success.dtype != np.bool_
            or not np.isfinite(actions).all() or not np.isfinite(proposed).all()):
        raise ValueError("invalid frame/action/success alignment")
    rewards = np.asarray(result["rewards"], dtype=np.float32)
    terminated = np.asarray(result["terminated"], dtype=bool)
    truncated = np.asarray(result["truncated"], dtype=bool)
    if any(x.shape != (n,) for x in (rewards, terminated, truncated)) or not np.isfinite(rewards).all():
        raise ValueError("invalid transition outcomes")
    if n > plan.max_steps or np.any(terminated[:-1] | truncated[:-1] | success[:-1]):
        raise ValueError("rollout continued past its first terminal or successful transition")
    if not (terminated[-1] or truncated[-1] or success[-1] or n == plan.max_steps):
        raise ValueError("rollout ended without an observed stop condition")
    video = directory / "episode.mp4"
    write_rgb_video(video, frames, plan.fps)
    validate_video(video, n + 1, plan.fps)
    trajectory = directory / "trajectory.npz"
    np.savez_compressed(trajectory, actions=actions, proposed_actions=proposed, success=success,
                        rewards=rewards, terminated=terminated, truncated=truncated,
                        timestamps=np.arange(n + 1) / plan.fps)
    first = np.flatnonzero(success)
    record = {**identity, "frames": n + 1, "steps": n, "fps": plan.fps,
              "ever_success": bool(success.any()), "final_success": bool(success[-1]),
              "first_success_frame": int(first[0] + 1) if len(first) else None,
              "outcome": "success" if len(first) else "no_success_within_budget",
              "stop_reason": ("success" if len(first) else "terminated" if terminated[-1]
                              else "environment_time_limit" if truncated[-1] else "collection_step_cap"),
              "video_sha256": digest(video), "trajectory_sha256": digest(trajectory),
              "plan_sha256": plan.sha256}
    write_json(directory / "receipt.json", record)
    return record


def read_receipt(directory, plan):
    record = json.loads((directory / "receipt.json").read_text())
    if record["plan_sha256"] != plan.sha256:
        raise ValueError("receipt belongs to a different plan")
    task_id, attempt = record["task_id"], record["attempt"]
    if (task_id not in plan.task_ids or type(attempt) is not int or not 0 <= attempt < plan.max_attempts_per_task
            or directory.name != f"attempt-{attempt:04d}" or directory.parent.name != f"task-{task_id:02d}"
            or record["episode_id"] != f"{plan.suite}/task-{task_id:02d}/attempt-{attempt:04d}"
            or record["seed"] != plan.seed + task_id * plan.max_attempts_per_task + attempt):
        raise ValueError("receipt identity differs from its task/attempt path")
    for file, key in (("episode.mp4", "video_sha256"), ("trajectory.npz", "trajectory_sha256")):
        if digest(directory / file) != record[key]:
            raise ValueError(f"corrupt completed artifact: {directory / file}")
    with np.load(directory / "trajectory.npz", allow_pickle=False) as data:
        success = data["success"]
        n = len(success)
        first = np.flatnonzero(success)
        if (success.dtype != np.bool_ or success.shape != (record["steps"],)
                or n < 1 or record["frames"] != n + 1 or record["fps"] != plan.fps
                or record["ever_success"] != bool(success.any())
                or record["final_success"] != bool(success[-1])
                or record["first_success_frame"] != (int(first[0] + 1) if len(first) else None)
                or data["actions"].shape != (n, 7)
                or not np.array_equal(data["timestamps"], np.arange(n + 1) / plan.fps)):
            raise ValueError("receipt outcome/geometry differs from saved simulator transitions")
    return record


def collect_task(plan, output, task_id, runtime, *, resume=False):
    """One writer/task; callers can run disjoint tasks on separate leased GPUs."""
    if task_id not in plan.task_ids:
        raise ValueError("task not in plan")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    # Atomic mkdir gives each task an exclusive writer, even in separate processes.
    lock = output / f"task-{task_id:02d}.lock"
    lock.mkdir()
    try:
        task_root = output / f"task-{task_id:02d}"
        if task_root.exists() and not resume:
            raise FileExistsError("task exists; use --resume with the identical plan and revision")
        task_root.mkdir(exist_ok=True)
        identity = {"plan_sha256": plan.sha256, "git_commit": runtime.provenance["git_commit"]}
        identity_file = task_root / "identity.json"
        if identity_file.exists() and json.loads(identity_file.read_text()) != identity:
            raise ValueError("resume requires identical plan and code commit")
        write_json(identity_file, identity)
        write_json(task_root / "provenance.json", runtime.provenance)
        records = []
        for attempt in range(plan.max_attempts_per_task):
            if attempt >= plan.natural_attempts_per_task:
                selected = select_episodes(records, plan)
                if selected is not None:
                    report = {"complete": True, "task_id": task_id, "plan_sha256": plan.sha256,
                              "attempts": records, "selected_ids": [r["episode_id"] for r in selected]}
                    write_json(task_root / "task-report.json", report)
                    return report
            mode = intervention(plan, attempt, records)
            seed = plan.seed + task_id * plan.max_attempts_per_task + attempt
            directory = task_root / f"attempt-{attempt:04d}"
            if (directory / "receipt.json").exists():
                record = read_receipt(directory, plan)
                if record["seed"] != seed or record["intervention"] != mode or record["attempt"] != attempt:
                    raise ValueError("receipt identity differs from deterministic schedule")
                # Pinned LIBERO advances its benchmark init-state counter on reset.
                runtime.skip_reset(seed)
                records.append(record)
                continue
            if directory.exists():
                directory.rename(task_root / f"abandoned-{attempt:04d}-{time.time_ns()}")
            # If late interventions still yield too few failures, intervene from
            # reset in the remaining bounded attempts. Never force an outcome label.
            start = (0 if attempt - plan.natural_attempts_per_task >= plan.min_failures_per_task
                     else int(plan.max_steps * plan.intervention_start_fraction))
            try:
                wall_start = time.monotonic()
                result = runtime.run(seed, mode, start)
                rollout_wall_seconds = time.monotonic() - wall_start
                record = save_episode(directory, result, {
                    "episode_id": f"{plan.suite}/task-{task_id:02d}/attempt-{attempt:04d}",
                    "task_id": task_id, "task": runtime.task, "seed": seed, "attempt": attempt,
                    "init_state_index": runtime.init_state_index(attempt),
                    "intervention": mode, "intervention_start_step": start if mode != "none" else None,
                    "rollout_wall_seconds": rollout_wall_seconds,
                }, plan)
            except Exception as exc:
                # Error classes only: upstream exception strings may contain credentials/URLs.
                error = {"attempt": attempt, "seed": seed, "error_type": type(exc).__name__,
                         "scope": "collection error; not an outcome label"}
                write_json(task_root / f"error-{attempt:04d}-{time.time_ns()}.json", error)
                write_json(task_root / "error.json", error)
                raise
            records.append(record)
            write_json(task_root / "progress.json", {"attempts": len(records),
                       "successes": sum(r["ever_success"] for r in records),
                       "failures": sum(not r["ever_success"] for r in records)})
        selected = select_episodes(records, plan)
        report = {"complete": selected is not None, "task_id": task_id, "plan_sha256": plan.sha256,
                  "attempts": records, "selected_ids": [r["episode_id"] for r in selected] if selected else []}
        write_json(task_root / "task-report.json", report)
        if selected is None:
            raise RuntimeError("attempt budget exhausted before outcome quotas; inspect task-report.json")
        return report
    finally:
        lock.rmdir()


@dataclass(frozen=True)
class ReleaseScope:
    schema_version: int
    collection_plan_sha256: str
    task_ids: tuple[int, ...]
    selection: str = "quota"
    repo_id: str | None = None

    @classmethod
    def read(cls, path):
        value = json.loads(Path(path).read_text())
        if not isinstance(value, dict) or not isinstance(value.get("task_ids"), list):
            raise ValueError("release scope needs a list of task IDs")
        return cls(**{**value, "task_ids": tuple(value["task_ids"])})

    def validate(self, plan):
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("unsupported release scope version")
        if self.collection_plan_sha256 != plan.sha256:
            raise ValueError("release scope belongs to a different collection plan")
        if self.selection not in ("quota", "all-attempts"):
            raise ValueError("unsupported release collection selection")
        if self.repo_id is not None and not _valid_repo_id(self.repo_id):
            raise ValueError("release repo_id needs a valid owner/name")
        selected = tuple(task for task in plan.task_ids if task in self.task_ids)
        if (any(type(task) is not int for task in self.task_ids) or not selected
                or selected != self.task_ids
                or (self.selection == "quota" and len(selected) == len(plan.task_ids))):
            raise ValueError("release scope must list distinct tasks in plan order; quota scopes use a proper subset")

    def metadata(self):
        value = asdict(self)
        if self.selection == "quota":
            del value["selection"]
        if self.repo_id is None:
            del value["repo_id"]
        return value

    @property
    def sha256(self):
        return hashlib.sha256(json.dumps(self.metadata(), sort_keys=True).encode()).hexdigest()


def release_repo_id(plan, scope):
    return plan.repo_id if scope is None or scope.repo_id is None else scope.repo_id


def _release_tasks(plan, scope):
    if scope is None:
        return plan.task_ids
    scope.validate(plan)
    return scope.task_ids


def _verify_release_request(plan, root, scope):
    tasks = _release_tasks(plan, scope)
    root = Path(root)
    if json.loads((root / "collection-plan.json").read_text()) != asdict(plan):
        raise ValueError("sealed release uses a different collection plan")
    scope_path = root / "release-scope.json"
    sealed_scope = ReleaseScope.read(scope_path) if scope_path.exists() else None
    if sealed_scope != scope:
        raise ValueError("sealed release scope differs from the requested scope")
    return tasks


def prepare_release(plan, collection, output, *, scope=None):
    """Package audited receipts under the original collection plan."""
    collection, output = Path(collection), Path(output)
    if output.exists():
        raise FileExistsError(output)
    rows, episodes, attempts, provenances, errors = [], [], [], [], []
    sources = []
    all_attempts = scope is not None and scope.selection == "all-attempts"
    for task_id in _release_tasks(plan, scope):
        task_root = collection / f"task-{task_id:02d}"
        report = json.loads((task_root / "task-report.json").read_text())
        if ((not report["complete"] and not all_attempts) or report["plan_sha256"] != plan.sha256
                or report["task_id"] != task_id):
            raise ValueError("incomplete or mismatched task report")
        records = [read_receipt(task_root / f'attempt-{r["attempt"]:04d}', plan) for r in report["attempts"]]
        if [r["attempt"] for r in records] != list(range(len(records))):
            raise ValueError("task receipts must cover consecutive attempts")
        selected = select_episodes(records, plan)
        if (report["complete"] != (selected is not None)
                or report["selected_ids"] != [r["episode_id"] for r in (selected or [])]):
            raise ValueError("task selection does not match the fixed quota rule")
        if not report["complete"] and len(records) != plan.max_attempts_per_task:
            raise ValueError("all-attempts release requires a finished or budget-exhausted task")
        provenance = json.loads((task_root / "provenance.json").read_text())
        provenances.append(provenance)
        attempts.extend(records)
        errors.extend({"task_id": task_id, **json.loads(p.read_text())}
                      for p in sorted(task_root.glob("error-*.json")))
        for r in records if all_attempts else selected:
            stem = f'task-{task_id:02d}-attempt-{r["attempt"]:04d}'
            row = {**r, "file_name": f"{stem}.mp4", "trajectory_file": f"trajectories/{stem}.npz",
                   "split_assignment": "unassigned", "duration_seconds": (r["frames"] - 1) / r["fps"]}
            rows.append(row)
            episodes.append(Episode(r["episode_id"], "unassigned", r["task"], "observation.images.image",
                            f"videos/{stem}.mp4", tuple(np.arange(r["frames"]) / r["fps"]), r["fps"]))
            sources.append((task_root / f'attempt-{r["attempt"]:04d}', stem))
    if len({json.dumps(p, sort_keys=True) for p in provenances}) != 1:
        raise ValueError("task runtime provenance differs; do not mix code/runtime/assets")
    output.mkdir(parents=True)
    (output / "videos").mkdir()
    (output / "trajectories").mkdir()
    for source, stem in sources:
        shutil.copy2(source / "episode.mp4", output / "videos" / f"{stem}.mp4")
        shutil.copy2(source / "trajectory.npz", output / "trajectories" / f"{stem}.npz")
    (output / "videos/metadata.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    write_json(output / "collection-plan.json", asdict(plan))
    write_json(output / "provenance.json", provenances[0])
    write_json(output / "attempt-ledger.json", attempts)
    write_json(output / "collection-errors.json", errors)
    source = {"kind": "generated-libero-collection", "plan_sha256": plan.sha256,
              "provenance": provenances[0],
              "labels": "per-transition simulator task success; no intermediate failure event inferred"}
    if scope is not None:
        write_json(output / "release-scope.json", scope.metadata())
        source.update(release_scope=scope.metadata(), release_scope_sha256=scope.sha256)
    write_manifest(output / "episodes.json", episodes, source)
    (output / "README.md").write_text(dataset_card(plan, rows, scope=scope))
    inventory = {str(p.relative_to(output)): digest(p) for p in sorted(output.rglob("*")) if p.is_file()}
    write_json(output / "release-inventory.json", inventory)
    return rows


def dataset_card(plan, rows, *, scope=None):
    repo_id = release_repo_id(plan, scope)
    failures = sum(not r["ever_success"] for r in rows)
    induced = sum(r["intervention"] != "none" for r in rows)
    release_id = plan.sha256 if scope is None else scope.sha256
    all_attempts = scope is not None and scope.selection == "all-attempts"
    selection_note = (
        "This release contains all valid recorded attempts for the included tasks."
        if all_attempts else "This release contains episodes selected using per-task quotas."
    )
    scope_note = ""
    if scope is not None:
        included = ", ".join(map(str, scope.task_ids))
        omitted = ", ".join(str(task) for task in plan.task_ids if task not in scope.task_ids)
        omitted_note = f" Task IDs outside this release: {omitted}." if omitted else ""
        scope_note = (
            f"\nThe release covers task IDs {included}.{omitted_note} "
            "`release-scope.json` binds the inventory to the original "
            "collection plan. The attempt ledger covers the included tasks.\n"
        )
    return f'''---
pretty_name: LIBERO event forecasting trajectories
tags:
- robotics
- video
- libero
configs:
- config_name: default
  data_files:
  - split: train
    path: releases/{release_id}/videos/**
---
# Generated LIBERO event forecasting videos

{len(rows)} simulated LIBERO-10 trajectories, including {failures} without task
success within the collection budget; {induced} trajectories used declared action
interventions. These are **simulated robotics videos**, not physical robot footage.
{scope_note}
## Load videos

```python
from datasets import load_dataset, Video
ds = load_dataset("videofolder", data_dir="hf://datasets/{repo_id}/releases/{release_id}/videos", split="train")
ds = ds.cast_column("video", Video(decode=False))
```

The storage partition `train` is an inventory, **not an experimental split**.
All episode split assignments remain `unassigned`. Freeze task-held-out folds
before training; group repeated task/init-state variants together for episode
splits. Never split overlapping windows at random.

## Outcomes and labels

The first video frame is the reset observation. Action i yields video frame i+1;
`success[i]` in its NPZ is the simulator predicate on that resulting frame.
`first_success_frame` follows that convention. Videos include the final observation.
Failure means **no observed task success by the recorded stop**, not a timed
mechanical failure, and not proof the task could never succeed. No exceptions or
broken recordings are labeled as failures. Tail forecast labels require censoring.

## Collection and limitations

See `collection-plan.json`, `provenance.json`, `attempt-ledger.json`, and the
checksummed `release-inventory.json`. {selection_note}
Attempt budgets and stopping rules affect observed outcome rates. All valid candidate outcomes, including
unselected attempts, are in the ledger. Natural and induced outcomes must be
reported separately. Interventions may create visual shortcuts; report natural-only
performance and stratify by intervention. Simulator nondeterminism remains possible.
The policy is pretrained; there is no robot-policy training in this collection.

Frames are canonical LeRobot external-camera RGB (pinned LIBERO adapter rotates
raw images 180 degrees). Physical timestamps are control-step indices / {plan.fps} Hz,
not wall-clock inference time. State/action arrays are supervision/provenance and
must not become video-model inputs accidentally. Task language and intervention
metadata are likewise not automatic model inputs.

## Sources and licensing

LIBERO: https://github.com/Lifelong-Robot-Learning/LIBERO
LeRobot: https://github.com/huggingface/lerobot
Policy: https://huggingface.co/{plan.policy_id}/tree/{plan.policy_revision}
Assets: https://huggingface.co/datasets/lerobot/libero-assets/tree/{plan.assets_revision}

Generated by Sunil Kumar and Aditya Jain's NYU Computer Vision project.
Upstream code, checkpoint, and scene assets retain their respective terms.
No new blanket license is asserted for third-party assets. This release makes
no claim about event-prediction quality or suitability outside this simulation.
'''


def verify_release(root):
    root = Path(root)
    inventory = json.loads((root / "release-inventory.json").read_text())
    actual = {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()
              and p.name != "release-inventory.json"}
    if actual != set(inventory) or any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("release inventory changed or contains symlinks")
    for name, sha in inventory.items():
        if digest(root / name) != sha:
            raise ValueError(f"release checksum mismatch: {name}")
    return inventory


def upload_release(plan, root, *, scope=None, api=None):
    from huggingface_hub import HfApi
    verify_release(root)
    repo_id = release_repo_id(plan, scope)
    _verify_release_request(plan, root, scope)
    release_id = plan.sha256 if scope is None else scope.sha256
    api = api or HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id, repo_type="dataset", private=not plan.public, exist_ok=True)
    # Never upload arbitrary collection roots, local env files, logs or staging files.
    info = api.upload_folder(repo_id=repo_id, repo_type="dataset", folder_path=str(root),
                             path_in_repo=f"releases/{release_id}",
                             commit_message=f"Upload verified LIBERO release {release_id[:12]}",
                             ignore_patterns=[".cache/**"])
    # Publish discovery metadata only once every referenced file is committed.
    card = api.upload_file(repo_id=repo_id, repo_type="dataset", path_or_fileobj=str(Path(root) / "README.md"),
                           path_in_repo="README.md", parent_commit=info.oid,
                           commit_message="Point dataset card to the verified video release")
    return {"repo_id": repo_id, "release_path": f"releases/{release_id}", "commit": card.oid}


def load_release(root, *, cache_dir=None):
    """Return a native Hugging Face Dataset, independently of PyTorch Dataset."""
    from datasets import Video, load_dataset
    verify_release(root)
    dataset = load_dataset("videofolder", data_dir=str(Path(root) / "videos"), split="train", cache_dir=cache_dir)
    return dataset.cast_column("video", Video(decode=False))


def validate_hf_release(plan, root, *, scope=None):
    tasks = _verify_release_request(plan, root, scope)
    dataset = load_release(root)
    metadata = dataset.select_columns(["task_id", "ever_success", "episode_id", "split_assignment"])
    counts, successes, outcomes = Counter(), Counter(), {}
    for row in metadata:
        task_id = row["task_id"]
        if (task_id not in tasks or row["episode_id"] in outcomes
                or row["split_assignment"] != "unassigned" or type(row["ever_success"]) is not bool):
            raise ValueError("invalid native HF Dataset episode identity or outcome")
        outcomes[row["episode_id"]] = (task_id, row["ever_success"])
        counts[task_id] += 1
        successes[task_id] += row["ever_success"]
    if scope is not None and scope.selection == "all-attempts":
        ledger = json.loads((Path(root) / "attempt-ledger.json").read_text())
        expected = {r["episode_id"]: (r["task_id"], r["ever_success"]) for r in ledger}
        if outcomes != expected or len(expected) != len(ledger) or set(counts) != set(tasks):
            raise ValueError("native HF Dataset differs from the all-attempts ledger")
    else:
        for task_id in tasks:
            if (counts[task_id] != plan.episodes_per_task or successes[task_id] < plan.min_successes_per_task
                    or counts[task_id] - successes[task_id] < plan.min_failures_per_task):
                raise ValueError(f"native HF Dataset does not match task {task_id} quotas")
    return {
        "rows": len(dataset), "features": str(dataset.features),
        "tasks": {task_id: {"successes": successes[task_id], "failures": counts[task_id] - successes[task_id]}
                  for task_id in tasks},
    }


def labels(source, cache, output, horizon):
    """Bind censored success-within-horizon targets to the existing LIBERO cache."""
    if not math.isfinite(horizon) or horizon <= 0:
        raise ValueError("horizon must be finite and positive")
    source, cache, output = Path(source), Path(cache), Path(output)
    if output.exists():
        raise FileExistsError(output)
    verify_release(source.parent)
    episodes, _ = read_manifest(source)
    by_id = {e.episode_id: e for e in episodes}
    rows = [json.loads(line) for line in (source.parent / "videos/metadata.jsonl").read_text().splitlines()]
    outcomes = {r["episode_id"]: r for r in rows}
    report = json.loads(cache.read_text())
    if report.get("manifest_sha256") != digest(source):
        raise ValueError("cache does not reference this exact source manifest")
    config_value = dict(report["window_config"])
    config_value["future_offsets_seconds"] = tuple(config_value["future_offsets_seconds"])
    if config_value.get("resize") is not None:
        config_value["resize"] = tuple(config_value["resize"])
    config = WindowConfig(**config_value)
    records, seen = [], set()
    for w in report["windows"]:
        e = by_id[w["episode_id"]]
        r = outcomes[e.episode_id]
        key = (e.episode_id, w["window_start_frame"])
        if key in seen or w["window_start_frame"] < 0 or w["window_start_frame"] % config.window_stride:
            raise ValueError("cache contains duplicate or off-stride windows")
        seen.add(key)
        cutoff_frame = w["window_start_frame"] + config.observed_span
        if not 0 <= cutoff_frame < len(e.timestamps):
            raise ValueError("cache window lies outside its source episode")
        cutoff = e.timestamps[cutoff_frame]
        payload = (cache.parent / w["file"]).resolve()
        if not payload.is_relative_to(cache.parent.resolve()):
            raise ValueError("cache payload escapes its root")
        with np.load(payload, allow_pickle=False) as archive:
            if (str(archive["episode_id"].item()) != e.episode_id
                    or not math.isclose(float(archive["cutoff_seconds"].item()), cutoff, abs_tol=1e-6)):
                raise ValueError("cache payload identity/timing mismatch")
        end = cutoff + horizon
        event = r["first_success_frame"]
        event_time = event / e.fps if event is not None else math.inf
        at_risk = cutoff < event_time
        positive = at_risk and event_time <= end
        valid = at_risk and (positive or e.timestamps[-1] + 1e-8 >= end)
        records.append({"sample_id": f'{e.episode_id}/window-{w["window_start_frame"]:08d}',
                        "target": [float(positive), float(valid)]})
    write_json(output, {"schema_version": 1, "cache_manifest_sha256s": [digest(cache)],
               "definition": "[task_success_within_horizon, supervision_mask]; strictly after cutoff, inclusive horizon end; censor short tails and post-success cutoffs",
               "horizon_seconds": horizon, "source_manifest_sha256": digest(source), "records": records})
    return {"windows": len(records), "supervised": sum(r["target"][1] for r in records),
            "positive": sum(r["target"][0] for r in records)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("collect")
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--task-id", type=int, required=True)
    p.add_argument("--resume", action="store_true")
    for name in ("prepare", "upload", "validate-hf"):
        p = sub.add_parser(name)
        p.add_argument("--plan", type=Path, required=True)
        p.add_argument("--release-scope", type=Path, help="explicit release selection under the original plan")
        if name == "prepare":
            p.add_argument("--collection", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True, help="release directory")
    p = sub.add_parser("labels")
    p.add_argument("--source-manifest", type=Path, required=True)
    p.add_argument("--cache-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--horizon-seconds", type=float, required=True)
    args = parser.parse_args(argv)
    if args.command == "labels":
        result = labels(args.source_manifest, args.cache_manifest, args.output, args.horizon_seconds)
    else:
        plan = CollectionPlan.read(args.plan)
        scope_path = getattr(args, "release_scope", None)
        scope = ReleaseScope.read(scope_path) if scope_path is not None else None
        if args.command == "collect":
            from .collection_runtime import LiberoRuntime
            runtime = LiberoRuntime(plan, args.output, args.task_id)
            try:
                result = collect_task(plan, args.output, args.task_id, runtime, resume=args.resume)
            finally:
                runtime.close()
        elif args.command == "prepare":
            rows = prepare_release(plan, args.collection, args.output, scope=scope)
            result = {"episodes": len(rows), "failures": sum(not r["ever_success"] for r in rows)}
        elif args.command == "validate-hf":
            result = validate_hf_release(plan, args.output, scope=scope)
        else:
            result = upload_release(plan, args.output, scope=scope)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
