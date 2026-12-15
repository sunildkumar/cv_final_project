"""Linux-only LIBERO smoke test and pinned LeRobot policy rollout launcher.

These commands must run in server/.venv, not the ordinary CPU project env.
"""

import argparse
from fractions import Fraction
import hashlib
import importlib.util
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

import av
import numpy as np

from .data import Episode, write_manifest

LEROBOT_REVISION = "e5be0c16be1df4ae004abb4167842a7456c4cd54"


def preflight(require_cuda=False):
    if sys.platform != "linux":
        raise RuntimeError("LIBERO server commands require Linux; use the offline loader on macOS")
    import torch
    direct = distribution("lerobot").read_text("direct_url.json")
    installed_revision = json.loads(direct or "{}").get("vcs_info", {}).get("commit_id")
    if installed_revision != LEROBOT_REVISION:
        raise RuntimeError("LeRobot source revision differs from the inspected API; sync server/uv.lock")
    available = torch.cuda.is_available()
    if require_cuda and not available:
        raise RuntimeError("CUDA unavailable: check nvidia-smi, torch wheel, and driver compatibility")
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "torch_cuda_runtime": torch.version.cuda,
            "cuda_available": available,
            "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
            "lerobot": version("lerobot"), "hf_libero": version("hf-libero"),
            "lerobot_revision": installed_revision}


def configure_libero(output):
    """Avoid upstream's interactive first-import prompt using run-local config."""
    spec = importlib.util.find_spec("libero")
    if spec is None or not spec.submodule_search_locations:
        raise RuntimeError("libero package unavailable; sync the server environment on Linux")
    outer = Path(next(iter(spec.submodule_search_locations)))
    candidates = [outer / "libero", outer]
    root = next((p for p in candidates if (p / "bddl_files").is_dir()), None)
    if root is None:
        raise RuntimeError("installed LIBERO package does not contain bddl_files")
    # Use an existing explicitly chosen config; otherwise keep config in this run.
    if "LIBERO_CONFIG_PATH" not in os.environ:
        os.environ["LIBERO_CONFIG_PATH"] = str(Path(output).resolve() / "libero-config")
    directory = Path(os.environ["LIBERO_CONFIG_PATH"])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "config.yaml"
    if not path.exists():
        import yaml
        path.write_text(yaml.safe_dump({
            "benchmark_root": str(root), "bddl_files": str(root / "bddl_files"),
            "init_states": str(root / "init_files"), "assets": str(root / "assets"),
            "datasets": str(Path(output).resolve() / "unused-demonstrations"),
        }))


def select_task(suite_name, query):
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[suite_name](task_order_index=0)
    matches = [(i, suite.get_task(i)) for i in range(suite.get_num_tasks())
               if query.lower() in suite.get_task(i).language.lower()
               or query.lower() in suite.get_task(i).name.lower()]
    if len(matches) != 1:
        names = [suite.get_task(i).language for i in range(suite.get_num_tasks())]
        raise ValueError(f"task query must match exactly one task; matched {len(matches)}. Choices: {names}")
    index, task = matches[0]
    return suite, index, task


def ensure_assets(output, revision="main"):
    """Pin the hf-libero 0.1.5 external asset set before creating environments."""
    from huggingface_hub import HfApi, snapshot_download
    import libero.libero as libero
    repo_id = "lerobot/libero-assets"
    sha = HfApi().dataset_info(repo_id, revision=revision).sha
    path = Path(snapshot_download(repo_id, repo_type="dataset", revision=sha))
    required = ("articulated_objects", "stable_scanned_objects", "turbosquid_objects", "stable_hope_objects")
    if not all((path / name).is_dir() for name in required):
        raise RuntimeError("pinned LIBERO asset snapshot lacks required object directories")
    # The pinned hf-libero helper otherwise uses an unversioned ~/.cache copy.
    # Bind its documented-in-source cache before environments import object code.
    if not hasattr(libero, "_assets_path_cache"):
        raise RuntimeError("hf-libero asset interface changed; inspect the pinned server dependency")
    libero._assets_path_cache = str(path)
    # Some paths still use get_libero_path('assets'). Copy the user's/default
    # config into this run; never overwrite an existing external configuration.
    import yaml
    config = yaml.safe_load(Path(libero.config_file).read_text())
    config["assets"] = str(path)
    resolved = Path(output).resolve() / "resolved-libero-config"
    resolved.mkdir()
    config_file = resolved / "config.yaml"
    config_file.write_text(yaml.safe_dump(config))
    libero.config_file = str(config_file)
    os.environ["LIBERO_CONFIG_PATH"] = str(resolved)
    os.environ["CV_LIBERO_ASSETS_PATH"] = str(path)
    report = {"repo_id": repo_id, "revision": sha, "snapshot_path": str(path)}
    (Path(output) / "assets.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def write_rgb_video(path, frames, fps, *, intra_only=False):
    """Write one recorded RGB episode, including initial and final observations."""
    frames = np.asarray(frames)
    if frames.ndim != 4 or frames.dtype != np.uint8 or frames.shape[-1] != 3 or len(frames) < 1:
        raise ValueError("frames must be nonempty uint8 [N,H,W,3]")
    if type(fps) is not int or fps < 1:
        raise ValueError("video fps must be a positive integer")
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("libx264", rate=fps)
        stream.width, stream.height = frames.shape[2], frames.shape[1]
        stream.pix_fmt = "yuv420p"
        stream.options = {"crf": "18"}
        if intra_only:
            stream.options = {"g": "1", "bf": "0", "tune": "zerolatency", "qp": "18", "threads": "2"}
        for index, rgb in enumerate(frames):
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            frame.pts, frame.time_base = index, Fraction(1, fps)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def smoke(output, suite_name="libero_10", query="microwave", seed=0, steps=200, fps=20):
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero import get_libero_path
    suite, task_id, task = select_task(suite_name, query)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    if not bddl.is_file():
        raise FileNotFoundError(bddl)
    # Direct simulator smoke, NOT expert demonstration or policy evaluation.
    env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256,
                             camera_widths=256, control_freq=fps)
    frames, times, actions, rewards, dones, successes = [], [], [], [], [], []
    try:
        env.seed(seed)
        observation = env.reset()
        initial_time = float(env.sim.data.time)
        for step in range(steps + 1):
            # Direct robosuite rendering is bottom-up; explicitly record the flip.
            frames.append(np.ascontiguousarray(observation["agentview_image"][::-1]))
            times.append(float(env.sim.data.time) - initial_time)
            if step == steps:
                break
            action = np.zeros(7, dtype=np.float32)
            observation, reward, done, _ = env.step(action)
            actions.append(action)
            rewards.append(float(reward))
            dones.append(bool(done))
            successes.append(bool(env.check_success()))
            if done:
                # Keep the terminal observation aligned with the last action.
                frames.append(np.ascontiguousarray(observation["agentview_image"][::-1]))
                times.append(float(env.sim.data.time) - initial_time)
                break
    finally:
        env.close()
    episode = Episode(f"smoke/{suite_name}/{task_id}/seed-{seed}", "smoke", task.language,
                      "agentview_image_flipud", "episode.mp4", tuple(times), fps)
    write_rgb_video(output / "episode.mp4", frames, fps)
    np.savez_compressed(output / "trajectory.npz", actions=np.asarray(actions), rewards=rewards,
                        done=dones, success=successes, simulator_timestamps=times)
    source = {"kind": "neutral-action-simulator-smoke", "task_name": task.name, "task_id": task_id,
              "suite": suite_name, "seed": seed, "initialization": "seeded simulator reset; not benchmark init-state evaluation",
              "bddl_file": str(bddl), "bddl_sha256": hashlib.sha256(bddl.read_bytes()).hexdigest(),
              "orientation": "raw agentview_image flipped vertically; inspect before mixing camera conventions",
              "scope": "environment construction/stepping/rendering only; no policy success claimed"}
    source["assets"] = json.loads((output / "assets.json").read_text())
    write_manifest(output / "episodes.json", [episode], source)
    return source


def policy_command(policy_path, output, suite, task_id, seed, max_steps=None, rename_map=None):
    """One task/episode per process; do not reuse upstream recording directories."""
    command = [sys.executable, "-m", "cv_final_project.video.policy_eval",
               f"--policy.path={policy_path}", "--policy.device=cuda",
               "--env.type=libero", f"--env.task={suite}", f"--env.task_ids=[{task_id}]",
               "--env.max_parallel_tasks=1", "--eval.n_episodes=1", "--eval.batch_size=1",
               "--eval.use_async_envs=false", "--eval.recording=true",
               f"--output_dir={output}", f"--seed={seed}"]
    if max_steps is not None:
        command.append(f"--eval.max_episode_steps={max_steps}")
    if rename_map is not None:
        command.append(f"--rename_map={json.dumps(rename_map, separators=(',', ':'))}")
    return command


def rollout(args, output):
    from huggingface_hub import HfApi, snapshot_download
    from .lerobot import import_lerobot
    _, task_id, task = select_task(args.suite, args.task_query)
    info = HfApi().model_info(args.policy_id, revision=args.policy_revision)
    # Resolve and cache the whole checkpoint incl. policy processors/stats/tokenizer.
    policy_path = snapshot_download(args.policy_id, revision=info.sha)
    rename_map = json.loads(args.rename_map.read_text()) if args.rename_map else None
    report = {"policy_id": args.policy_id, "policy_revision": info.sha, "suite": args.suite,
              "task_id": task_id, "task_name": task.name, "episodes": [],
              "capped_steps": args.max_steps, "scope": "pretrained policy inference, no training or uploads"}
    report["assets"] = json.loads((output / "assets.json").read_text())
    for index in range(args.episodes):
        run = output / f"seed-{args.seed + index}"
        command = policy_command(policy_path, run, args.suite, task_id, args.seed + index, args.max_steps, rename_map)
        with (output / f"seed-{args.seed + index}.log").open("w") as log:
            # stdin disabled: fail rather than hang if upstream asks for setup input.
            subprocess.run(command, check=True, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        recordings = sorted(run.glob("recordings/**/meta/info.json"))
        if len(recordings) != 1:
            raise RuntimeError(f"expected one recorded dataset, found {len(recordings)}; inspect upstream layout/log")
        root = recordings[0].parent.parent
        manifest = run / "episodes.json"
        episodes = import_lerobot(root, manifest, [0], args.camera, "unassigned",
                                  f"rollout/{args.policy_id}/seed-{args.seed + index}")
        imported = json.loads(manifest.read_text())
        imported["source"]["policy"] = {"repo_id": args.policy_id, "revision": info.sha,
                                           "seed": args.seed + index}
        imported["source"]["assets"] = report["assets"]
        imported["source"]["timestamp_source"] = "LeRobot step index / environment render FPS; not wall-clock time"
        manifest.write_text(json.dumps(imported, indent=2) + "\n")
        report["episodes"].append({"manifest": str(manifest), "frames": len(episodes[0].timestamps)})
        (output / "rollout-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "tasks", "smoke", "rollout"))
    parser.add_argument("--output", type=Path, required=True, help="new run directory")
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--task-query", default="microwave", help="unique substring of task name/language")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=200, help="neutral smoke steps")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=None, help="optional rollout cap; capped success rates are not evaluation")
    parser.add_argument("--policy-id", default="lerobot/pi0_libero_finetuned")
    parser.add_argument("--policy-revision", default="main", help="resolved to a commit and recorded before use")
    parser.add_argument("--assets-revision", default="main", help="resolve and record scene asset commit before simulation")
    parser.add_argument("--camera", default="observation.images.image")
    parser.add_argument("--rename-map", type=Path, help="explicit checkpoint-specific observation key mapping JSON")
    args = parser.parse_args(argv)
    try:
        if args.seed < 0 or args.steps < 1 or args.episodes < 1 or (args.max_steps is not None and args.max_steps < 1):
            raise ValueError("seed must be nonnegative; steps/episodes/limits must be positive")
        report = preflight(require_cuda=args.command in ("preflight", "rollout"))
        args.output.mkdir(parents=True, exist_ok=False)
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        (args.output / "environment.json").write_text(json.dumps(report, indent=2) + "\n")
        if args.command != "preflight":
            configure_libero(args.output)
            if args.command == "tasks":
                from libero.libero import benchmark
                suite = benchmark.get_benchmark_dict()[args.suite](task_order_index=0)
                report = [{"id": i, "name": suite.get_task(i).name, "language": suite.get_task(i).language}
                          for i in range(suite.get_num_tasks())]
                (args.output / "tasks.json").write_text(json.dumps(report, indent=2) + "\n")
            elif args.command == "smoke":
                ensure_assets(args.output, args.assets_revision)
                report = smoke(args.output, args.suite, args.task_query, args.seed, args.steps)
            else:
                ensure_assets(args.output, args.assets_revision)
                report = rollout(args, args.output)
        print(json.dumps(report, indent=2))
    except (OSError, ValueError, RuntimeError, ImportError, subprocess.CalledProcessError) as exc:
        parser.exit(2, f"error: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
