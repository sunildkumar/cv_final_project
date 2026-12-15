"""Collect and audit grouped, post-release LIBERO Goal 2 episodes."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
from types import SimpleNamespace

import av
import numpy as np

from . import bottle_outcomes as outcomes
from .bottle_scenes import sample_scene
from .collection import CollectionPlan, digest, save_episode, validate_video, write_json
from .server import write_rgb_video
from .task3 import with_gpu
from .three_pilot import TASKS, sha, validate_observables

STDS = (0.0, 0.0, .05, .12, .20)
ANCHOR = 2  # Not among the ten benchmark indices selected for the prior pilot.
FILES = dict(video_sha256="full.mp4", trajectory_sha256="full-trajectory.npz",
             observables_sha256="observables.npz", native_receipt_sha256="native/receipt.json")
NATIVE = ("actions", "proposed_actions", "success", "rewards", "terminated", "truncated")


def make_plan(smoke, *, scene_count=None):
    pins = CollectionPlan.read(
        Path(__file__).resolve().parents[3] / "configs/video/libero-collection.json"
    )
    plan = dict(
        suite="libero_goal", task_id=2, policy_id=pins.policy_id,
        policy_revision=pins.policy_revision, assets_revision=pins.assets_revision,
        fps=outcomes.FPS, max_steps=300, noise_std=0,
        protocol="goal2-bottle-collection-v1", smoke=smoke,
        scene_count=scene_count if scene_count is not None else (3 if smoke else 200),
        scene_seed_base=70201000 if smoke else 70202000, anchor=ANCHOR,
        noise_sds=STDS, release_lookahead=outcomes.RELEASE_LOOKAHEAD,
        future_frames=outcomes.FUTURE_FRAMES, label_frames=outcomes.LABEL_FRAMES,
    )
    plan["sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    return SimpleNamespace(**plan)


def expected_identity(plan, scene, attempt):
    group = f"goal2-{'smoke' if plan.smoke else 'scene'}-{scene:04d}"
    scene_seed = plan.scene_seed_base + scene
    return dict(
        group_id=group, episode_id=f"{group}-attempt-{attempt}", scene_id=scene,
        attempt=attempt, scene_seed=scene_seed, seed=10 * scene_seed + int(attempt == 1),
        noise_seed=10 * scene_seed + attempt, noise_std=plan.noise_sds[attempt],
        plan_sha256=plan.sha256, video_path=f"scene-{scene:04d}/attempt-{attempt}/full.mp4",
    )


def full_video_check(path, frames, fps):
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        if float(stream.average_rate) != fps:
            raise ValueError(f"incorrect fps in {path}")
        count = 0
        for i, frame in enumerate(video.decode(stream)):
            if (not frame.key_frame or int(frame.pict_type) != 1 or frame.pts is None
                    or abs(float(frame.pts * frame.time_base) - i / fps) > 1e-4):
                raise ValueError(f"inter frame or incorrect PTS at {path}:{i}")
            count += 1
        if count != frames:
            raise ValueError(f"incorrect frame count in {path}")


def save_attempt(stage, result, identity, plan):
    stage.mkdir()
    a, f = result["observables"], result["frames"]
    n = result["native_end_frame"]
    validate_observables(a, result["success"])
    if not np.allclose(np.diff(a["sim_time"]), 1 / plan.fps, atol=1e-6, rtol=0):
        raise ValueError("simulator reset or irregular timing")
    if not np.array_equal(result["actions"][:, 6], result["proposed_actions"][:, 6]):
        raise ValueError("intervention altered the gripper")
    label = outcomes.label(a)
    if label["release_frame"] is not None and len(f) <= label["release_frame"] + plan.future_frames:
        raise ValueError("post-release footage is incomplete")
    native = {k: np.asarray(result[k])[:n] for k in NATIVE}
    native["frames"] = f[:n + 1]
    row = save_episode(stage / "native", native, identity, plan)
    write_rgb_video(stage / "full.mp4", f, plan.fps, intra_only=True)
    full_video_check(stage / "full.mp4", len(f), plan.fps)
    np.savez_compressed(stage / "full-trajectory.npz", timestamps=np.arange(len(f)) / plan.fps,
                        **{k: result[k] for k in NATIVE})
    np.savez_compressed(stage / "observables.npz", **a)
    record = dict(
        **identity, **label, native_end_frame=n, native_success=row["ever_success"],
        native_first_success_frame=row["first_success_frame"], native_stop_reason=row["stop_reason"],
        first_frame=0, last_frame=len(f) - 1, frames_total=len(f), fps=plan.fps,
        camera="agentview canonical RGB 256x256", encoding="intra-only H.264 fixed QP 18",
        initial_frame_sha256=sha(f[0]), native_boundary_rgb_sha256=sha(f[n]),
        initial_state_sha256=sha(np.r_[a["qpos"][0], a["qvel"][0], a["target_pos"][0],
                                      a["target_rot"][0].ravel()]),
        sampling_noise_sha256=result["sampling_noise_sha256"], **{
            key: digest(stage / file) for key, file in FILES.items()
        },
    )
    write_json(stage / "receipt.json", record)
    return record


def verify_identity(directory, expected):
    row = json.loads((directory / "receipt.json").read_text())
    if any(row[k] != v for k, v in expected.items()):
        raise ValueError(f"receipt identity differs at {directory}")
    if any(digest(directory / path) != row[key] for key, path in FILES.items()):
        raise ValueError(f"receipt hash differs at {directory}")
    for path, key in (("episode.mp4", "video_sha256"), ("trajectory.npz", "trajectory_sha256")):
        native = json.loads((directory / "native/receipt.json").read_text())
        if digest(directory / "native" / path) != native[key]:
            raise ValueError(f"corrupt native artifact at {directory}")
    return row


def verify_group(rows):
    first = rows[0]
    for row in rows:
        if any(first[k] != row[k] for k in ("initial_frame_sha256", "initial_state_sha256")):
            raise ValueError(f"unpaired reset for {row['episode_id']}")
        tracks = first["sampling_noise_sha256"], row["sampling_noise_sha256"]
        overlap = min(map(len, tracks))
        if not overlap or (tracks[0][:overlap] == tracks[1][:overlap]) != (row["attempt"] != 1):
            raise ValueError(f"wrong policy draw relationship for {row['episode_id']}")


def collect(args, plan):
    from .collection_runtime import LiberoRuntime

    rt = LiberoRuntime(plan, args.output, plan.task_id)
    try:
        if TASKS["bottle"][2] != rt.task.lower() or rt.num_init_states != 50:
            raise ValueError(rt.task)
        repo = Path(__file__).resolve().parents[3]
        def release_record(status):
            return dict(
                source=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
                plan_sha256=plan.sha256, host=socket.gethostname(), gpu=args.gpu,
                gpu_family=rt.provenance["environment"]["gpu_names"], pid=os.getpid(),
                boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                process_start_ticks=Path("/proc/self/stat").read_text().split()[21],
                timestamp=datetime.now(timezone.utc).isoformat(),
                status=status, scenes=args.scenes, command=list(os.sys.argv),
            )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        receipt = args.output / f"lease-{args.gpu}-{stamp}.json"
        write_json(receipt, release_record("admitted"))
        for scene in args.scenes:
            scene_root = args.output / f"scene-{scene:04d}"
            scene_root.mkdir(parents=True, exist_ok=True)
            snapshot = scene_root / "initial.npz"
            rows = []
            for attempt, std in enumerate(plan.noise_sds):
                expected = expected_identity(plan, scene, attempt)
                directory = scene_root / f"attempt-{attempt}"
                if directory.exists():
                    record = verify_identity(directory, expected)
                else:
                    result = rt.run(
                        expected["seed"], "action_noise" if std else "none", 0,
                        scene_seed=expected["scene_seed"], snapshot=snapshot,
                        scene_sampler=sample_scene, native_index=plan.anchor,
                        noise_seed=expected["noise_seed"], noise_std=std,
                        sampling_scale=1., post_native=outcomes.stop_after_native,
                    )
                    full_identity = dict(
                        **expected, provenance=rt.provenance, gpu=args.gpu, language=rt.task,
                        initial_snapshot_sha256=digest(snapshot),
                        scene_report_sha256=digest(scene_root / "scene.json"),
                        init_state=rt.init_state_index(plan.anchor),
                    )
                    with tempfile.TemporaryDirectory(dir=scene_root) as tmp:
                        stage = Path(tmp) / "episode"
                        record = save_attempt(stage, result, full_identity, plan)
                        verify_group([*rows, record])
                        stage.rename(directory)
                rows.append(record)
                print(record["episode_id"], record["native_end_frame"], record["native_success"],
                      record["label_status"], record["release_frame"], record["last_frame"], flush=True)
            verify_group(rows)
        write_json(receipt.with_name(receipt.stem + "-finished.json"), release_record("finished"))
    finally:
        rt.close()


def audit(root, plan, *, partial=False, scenes=None):
    rows, starts, scene_summary = [], set(), {}
    for scene in range(plan.scene_count) if scenes is None else scenes:
        scene_dir = root / f"scene-{scene:04d}"
        dirs = [scene_dir / f"attempt-{attempt}" for attempt in range(len(plan.noise_sds))]
        if partial and not all(d.exists() for d in dirs):
            continue
        group = []
        for attempt, d in enumerate(dirs):
            row = verify_identity(d, expected_identity(plan, scene, attempt))
            full_video_check(d / "full.mp4", row["frames_total"], row["fps"])
            validate_video(d / "native/episode.mp4", row["native_end_frame"] + 1, row["fps"])
            for file, key in (("initial.npz", "initial_snapshot_sha256"),
                              ("scene.json", "scene_report_sha256")):
                if digest(scene_dir / file) != row[key]:
                    raise ValueError(f"corrupt scene inputs at {d}")
            with np.load(d / "observables.npz") as a, np.load(d / "full-trajectory.npz") as t, \
                    np.load(d / "native/trajectory.npz") as native:
                n = row["native_end_frame"]
                validate_observables(a, t["success"])
                for k in (*NATIVE, "timestamps"):
                    if not np.array_equal(native[k], t[k][:len(native[k])]):
                        raise ValueError(f"native boundary mismatch for {k} at {d}")
                if (len(t["success"]) != row["last_frame"] or len(native["success"]) != n
                        or np.any(t["success"][:n - 1] | t["terminated"][:n - 1] | t["truncated"][:n - 1])
                        or row["native_success"] != bool(a["success"][n])
                        or not np.array_equal(t["actions"][:, 6], t["proposed_actions"][:, 6])
                        or not np.allclose(np.diff(a["sim_time"]), 1 / plan.fps, atol=1e-6, rtol=0)):
                    raise ValueError(f"invalid trajectory at {d}")
                if attempt < 2 and not np.array_equal(t["actions"], t["proposed_actions"]):
                    raise ValueError(f"clean attempt changed actions at {d}")
                for k, value in outcomes.label(a).items():
                    if row[k] != value:
                        raise ValueError(f"invalid label for {k} at {d}")
                r = row["release_frame"]
                if r is not None and row["last_frame"] < r + plan.future_frames:
                    raise ValueError(f"post-release footage truncated at {d}")
            group.append(row)
        verify_group(group)
        if group[0]["initial_state_sha256"] in starts:
            raise ValueError(f"duplicate independent start at {scene_dir}")
        starts.add(group[0]["initial_state_sha256"])
        scene_summary[scene] = len(json.loads((scene_dir / "scene.json").read_text())["rejected"])
        rows.extend(group)
    if not rows:
        raise ValueError("no complete groups")
    manifest = root / ("manifest.partial.jsonl" if partial else "manifest.jsonl")
    with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as fp:
        temporary = Path(fp.name)
        for row in rows:
            fp.write(json.dumps(row, sort_keys=True) + "\n")
    temporary.replace(manifest)
    by_noise = {}
    for std in sorted(set(plan.noise_sds)):
        stratum = [r for r in rows if r["noise_std"] == std]
        by_noise[str(std)] = dict(attempts=len(stratum), native_success=sum(r["native_success"] for r in stratum),
                                  outcomes=Counter(r["label_status"] for r in stratum),
                                  classifier_eligible=sum(r["release_frame"] is not None
                                                          and r["release_frame"] >= 55
                                                          and r["upright_supported_at_2s"] is not None
                                                          for r in stratum))
    summary = dict(attempts=len(rows), independent_starts=len(starts), by_noise=by_noise,
                   rejected_proposals=sum(scene_summary.values()), manifest_sha256=digest(manifest))
    write_json(root / ("summary.partial.json" if partial else "summary.json"), summary)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["collect", "audit"])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--partial", action="store_true")
    parser.add_argument("--gpu")
    parser.add_argument("--scenes", nargs="+", type=int)
    args = parser.parse_args()
    plan = make_plan(args.smoke)
    if args.mode == "audit":
        audit(args.output, plan, partial=args.partial)
    else:
        if (not args.gpu or not args.scenes or len(args.scenes) != len(set(args.scenes))
                or any(not 0 <= s < plan.scene_count for s in args.scenes)):
            parser.error("collect requires a GPU UUID and distinct scene IDs within the plan")
        with_gpu(args, plan, collect)


if __name__ == "__main__":
    main()
