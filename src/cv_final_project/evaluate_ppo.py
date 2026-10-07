"""Evaluate pretrained PushCube PPO across seeds; save only failed videos."""

import argparse
from datetime import datetime
from importlib.metadata import version
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

from cv_final_project import pretrained_ppo
from cv_final_project.sim_video import configure_macos_graphics, positive_int


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=positive_int, default=100)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--steps", type=positive_int, default=50)
    parser.add_argument("--size", type=positive_int, default=256)
    parser.add_argument("--checkpoint", type=Path, default=pretrained_ppo.DEFAULT_CHECKPOINT)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    if args.start_seed < 0:
        parser.error("--start-seed must be nonnegative")
    if args.size % 2:
        parser.error("--size must be even for H.264 video")
    if args.output_dir is None:
        stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%d-%H%M%S")
        args.output_dir = Path("outputs") / f"ppo-seed-sweep-{stamp}"
    return args


def summarize(records):
    """Keep never-success and final failure distinct, including lost successes."""
    completed = len(records)
    final_successes = sum(row["success_final"] for row in records)
    ever_successes = sum(row["success_ever"] for row in records)
    return {
        "completed_episodes": completed,
        "successes_final": final_successes,
        "successes_ever": ever_successes,
        "success_rate_final": final_successes / completed if completed else None,
        "success_rate_ever": ever_successes / completed if completed else None,
        "failed_seeds": [row["seed"] for row in records if not row["success_ever"]],
        "final_failure_seeds": [row["seed"] for row in records if not row["success_final"]],
        "never_success_seeds": [row["seed"] for row in records if not row["success_ever"]],
        "lost_success_seeds": [
            row["seed"] for row in records if row["success_ever"] and not row["success_final"]
        ],
        "saved_videos": [row["video"] for row in records if row["video"] is not None],
    }


def run(args):
    configure_macos_graphics()
    import gymnasium as gym
    import imageio.v2 as imageio
    import mani_skill.envs  # noqa: F401 -- registers the task
    from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
    import numpy as np
    import torch
    from tqdm import tqdm

    torch.set_num_threads(1)
    checkpoint = args.checkpoint.expanduser().resolve()
    pretrained_ppo.ensure_checkpoint(checkpoint)
    output_dir = args.output_dir.expanduser().resolve()
    # Each sweep gets a fresh directory, so earlier experiment artifacts survive.
    output_dir.mkdir(parents=True, exist_ok=False)
    print(f"Results: {output_dir}", flush=True)
    print("Failure = never reached the task's success condition within the episode.", flush=True)
    base = gym.make(
        "PushCube-v1", num_envs=1, obs_mode="state",
        control_mode="pd_ee_delta_pose", sim_backend="physx_cpu",
        render_backend="sapien_cpu" if sys.platform == "darwin" else "gpu",
        render_mode="rgb_array", max_episode_steps=args.steps,
        human_render_camera_configs={
            "width": args.size, "height": args.size, "shader_pack": "minimal",
        },
    )
    env = ManiSkillVectorEnv(base, auto_reset=False, ignore_terminations=True)
    records = []
    try:
        observation, _ = env.reset(seed=args.start_seed)
        actor = pretrained_ppo.load_policy(checkpoint, observation.shape, env.action_space.shape)
        task = env.unwrapped
        fps = task.control_freq
        started = time.perf_counter()
        with (output_dir / "episodes.jsonl").open("w") as report, tqdm(
            total=args.count, desc="PPO seed sweep", unit="episode",
        ) as progress:
            for index in range(args.count):
                seed = args.start_seed + index
                if index:
                    observation, _ = env.reset(seed=seed)
                initial_cube = task.obj.pose.p[0].cpu().numpy().tolist()
                initial_goal = task.goal_region.pose.p[0].cpu().numpy().tolist()
                frames = [env.render()[0].cpu().numpy().copy()]
                success_ever = False
                first_success_step = None
                for step in range(args.steps):
                    with torch.inference_mode():
                        action = actor(observation.to(device="cpu", dtype=torch.float32)).numpy()
                    action = np.clip(action, env.action_space.low, env.action_space.high)
                    observation, _, terminated, truncated, info = env.step(action)
                    success = bool(info["success"].item())
                    success_ever |= success
                    if success and first_success_step is None:
                        first_success_step = step + 1
                    frames.append(env.render()[0].cpu().numpy().copy())
                    if bool(terminated.item()) or bool(truncated.item()):
                        break
                video = None
                if not success_ever:
                    video_path = output_dir / f"failed_seed_{seed:03d}.mp4"
                    imageio.mimwrite(
                        video_path, frames, fps=fps, codec="libx264",
                        pixelformat="yuv420p", macro_block_size=1,
                    )
                    video = video_path.name
                row = {
                    "seed": seed, "steps": step + 1,
                    "success_final": success, "success_ever": success_ever,
                    "first_success_step": first_success_step, "video": video,
                    "initial_cube_position": initial_cube,
                    "initial_goal_position": initial_goal,
                }
                records.append(row)
                report.write(json.dumps(row) + "\n")
                report.flush()
                progress.set_postfix(
                    successes=sum(row["success_ever"] for row in records),
                    failures=sum(not row["success_ever"] for row in records),
                    refresh=False,
                )
                progress.update()
                # Successful episodes never get a video file; the small per-episode
                # frame buffer is discarded before starting the next seed.
                del frames
        summary = {
            "status": "complete", "environment": "PushCube-v1", "policy": "pretrained-ppo",
            "start_seed": args.start_seed, "requested_episodes": args.count,
            "max_episode_steps": args.steps, "video_fps": fps,
            "video_size": [args.size, args.size],
            "failure_definition": "never-success-within-horizon",
            "episode_protocol": "full-horizon-no-auto-reset",
            "policy_input": "simulator-state", "policy_inference_device": "cpu",
            "control_mode": task.control_mode,
            "simulation_backend": task.backend.sim_backend,
            "render_backend": task.backend.render_backend,
            "checkpoint_repository": pretrained_ppo.MODEL_REPOSITORY,
            "checkpoint_revision": pretrained_ppo.MODEL_REVISION,
            "checkpoint_filename": pretrained_ppo.MODEL_FILENAME,
            "checkpoint_sha256": pretrained_ppo.MODEL_SHA256,
            "platform": sys.platform,
            "rollout_render_and_failure_encoding_seconds": time.perf_counter() - started,
            "versions": {name: version(name) for name in (
                "mani-skill-nightly", "sapien", "torch", "tqdm", "imageio",
            )},
            **summarize(records),
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"Task success (reached goal): {summary['successes_ever']}/{len(records)}")
        print(f"Success at final step: {summary['successes_final']}/{len(records)}")
        print(f"Failed seeds: {summary['failed_seeds']}")
        print(f"Saved {len(summary['saved_videos'])} failure videos; report: {output_dir / 'summary.json'}")
        return summary
    finally:
        env.close()


def main():
    try:
        run(parse_args())
    except (ImportError, RuntimeError, ValueError, OSError) as error:
        raise SystemExit(f"PPO evaluation failed: {error}") from error


if __name__ == "__main__":
    main()
