"""Render one scripted or pretrained PPO cube-pushing attempt, with CPU physics."""

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from importlib.metadata import version


def configure_macos_graphics():
    """Find installed Vulkan libraries without changing the user's shell profile."""
    if sys.platform != "darwin":
        return
    sdk = os.environ.get("VULKAN_SDK")
    prefixes = ([Path(sdk)] if sdk else []) + [
        Path("/opt/homebrew/opt/molten-vk"),
        Path("/usr/local/opt/molten-vk"),
    ]
    if not os.environ.get("VK_ICD_FILENAMES"):
        candidates = [
            prefix / folder / "vulkan/icd.d/MoltenVK_icd.json"
            for prefix in prefixes
            for folder in ("share", "etc")
        ]
        icd = next((path for path in candidates if path.is_file()), None)
        if icd is None:
            raise RuntimeError(
                "Mac rendering needs Vulkan/MoltenVK. Run "
                "`brew install molten-vk vulkan-loader`, or configure VULKAN_SDK "
                "and VK_ICD_FILENAMES as described in the README."
            )
        os.environ["VK_ICD_FILENAMES"] = str(icd)
    library_dirs = [prefix / "lib" for prefix in prefixes] + [
        Path("/opt/homebrew/opt/vulkan-loader/lib"),
        Path("/usr/local/opt/vulkan-loader/lib"),
    ]
    existing = os.environ.get("DYLD_LIBRARY_PATH", "")
    os.environ["DYLD_LIBRARY_PATH"] = ":".join(
        [str(path) for path in library_dirs if path.is_dir()]
        + ([existing] if existing else [])
    )


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("scripted", "ppo"), default="scripted")
    parser.add_argument("--checkpoint", type=Path, help="Pinned PPO checkpoint cache path")
    parser.add_argument("--output", type=Path, help="MP4 path; defaults depend on --policy")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=positive_int, help="Maximum steps: scripted 180, PPO 50")
    parser.add_argument("--size", type=positive_int, default=256, help="Square video width/height")
    args = parser.parse_args(argv)
    if args.output is None:
        name = "push_cube_ppo.mp4" if args.policy == "ppo" else "push_cube.mp4"
        args.output = Path("outputs") / name
    if args.steps is None:
        args.steps = 50 if args.policy == "ppo" else 180
    if args.checkpoint is not None and args.policy != "ppo":
        parser.error("--checkpoint requires --policy ppo")
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if args.size % 2:
        parser.error("--size must be even for H.264 video")
    if args.output.suffix.lower() != ".mp4":
        parser.error("--output must end in .mp4")
    return args


def run(args):
    configure_macos_graphics()
    # Optional native dependencies are imported only when running this demo.
    import gymnasium as gym
    import imageio.v2 as imageio
    import mani_skill.envs  # noqa: F401 -- registers the environments
    import numpy as np
    import torch
    from tqdm import tqdm

    torch.set_num_threads(1)
    actor = None
    policy_metadata = {}
    if args.policy == "ppo":
        from cv_final_project import pretrained_ppo

        checkpoint = (args.checkpoint or pretrained_ppo.DEFAULT_CHECKPOINT).expanduser().resolve()
        pretrained_ppo.ensure_checkpoint(checkpoint)
        policy_metadata = {
            "checkpoint_path": str(checkpoint),
            "checkpoint_sha256": pretrained_ppo.MODEL_SHA256,
            "checkpoint_repository": pretrained_ppo.MODEL_REPOSITORY,
            "checkpoint_revision": pretrained_ppo.MODEL_REVISION,
            "checkpoint_file": pretrained_ppo.MODEL_FILENAME,
            "action_selection": "deterministic-actor-mean-clipped-to-action-space",
        }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    print("Loading PushCube-v1 (one robot, CPU physics, one RGB camera)...", flush=True)
    env = gym.make(
        "PushCube-v1",
        num_envs=1,
        obs_mode="state",
        control_mode="pd_ee_delta_pose" if args.policy == "ppo" else "pd_ee_delta_pos",
        sim_backend="physx_cpu",
        render_backend="sapien_cpu" if sys.platform == "darwin" else "gpu",
        render_mode="rgb_array",
        human_render_camera_configs={
            "width": args.size, "height": args.size, "shader_pack": "minimal",
        },
        max_episode_steps=args.steps,
    )
    if args.policy == "ppo":
        from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv

        # Match the checkpoint author's full-horizon evaluation, without resets.
        env = ManiSkillVectorEnv(env, auto_reset=False, ignore_terminations=True)
    temporary = None
    try:
        observation, _ = env.reset(seed=args.seed)
        if args.policy == "ppo":
            actor = pretrained_ppo.load_policy(checkpoint, observation.shape, env.action_space.shape)
            print("Loaded pretrained PPO actor (35 state inputs → 7 actions, CPU).", flush=True)
        task = env.unwrapped
        cube = task.obj.pose.p[0].cpu().numpy().copy()
        goal = task.goal_region.pose.p[0].cpu().numpy().copy()
        fps = task.control_freq
        # A state-based script: approach above/behind the cube, lower, then push.
        # The Panda's normalized translation action +/-1 corresponds to +/-0.1 m.
        waypoints = [
            ("approach", np.array([cube[0] - 0.06, cube[1], 0.12])),
            ("lower", np.array([cube[0] - 0.06, cube[1], 0.025])),
            ("push", np.array([goal[0] - 0.025, cube[1], 0.025])),
            ("hold", np.array([goal[0] - 0.025, cube[1], 0.025])),
        ]
        with tempfile.NamedTemporaryFile(suffix=".mp4", dir=output.parent, delete=False) as file:
            temporary = Path(file.name)
        success_ever = False
        first_success_step = None
        started = time.perf_counter()
        with imageio.get_writer(
            temporary, fps=fps, codec="libx264", pixelformat="yuv420p", macro_block_size=1,
        ) as writer, tqdm(total=args.steps, desc="Robot attempt", unit="step") as progress:
            writer.append_data(env.render()[0].cpu().numpy())
            for step in range(args.steps):
                fraction = step / args.steps
                stage = 0 if fraction < 0.3 else 1 if fraction < 0.5 else 2 if fraction < 0.9 else 3
                if actor is None:
                    phase, target = waypoints[stage]
                    tcp = task.agent.tcp.pose.p[0].cpu().numpy()
                    # Limit movement to 1 cm per control step; keep the gripper closed.
                    delta = np.clip((target - tcp) / 0.1, -0.1, 0.1)
                    action = np.concatenate([delta, [-1.0]]).astype(np.float32)[None, :]
                else:
                    phase = "learned PPO"
                    with torch.inference_mode():
                        action = actor(observation.to(device="cpu", dtype=torch.float32)).numpy()
                    action = np.clip(action, env.action_space.low, env.action_space.high)
                observation, _, terminated, truncated, info = env.step(action)
                success = bool(info["success"].item())
                success_ever |= success
                if success and first_success_step is None:
                    first_success_step = step + 1
                writer.append_data(env.render()[0].cpu().numpy())
                progress.set_postfix(phase=phase, success=success, refresh=False)
                progress.update()
                if bool(terminated.item()) or bool(truncated.item()):
                    break
        elapsed = time.perf_counter() - started
        os.replace(temporary, output)
        temporary = None
        metadata = {
            "environment": "PushCube-v1",
            "policy": "pretrained-ppo" if actor is not None else "scripted-state-waypoints",
            "control_mode": task.control_mode,
            "policy_input": "simulator-state",
            **policy_metadata,
            "seed": args.seed, "steps": step + 1, "frames": step + 2,
            "video_fps": fps, "video_size": [args.size, args.size],
            "success_final": success, "success_ever": success_ever,
            "first_success_step": first_success_step,
            "episode_protocol": "full-horizon-no-reset" if actor is not None else "stop-on-termination",
            "rollout_and_encoding_seconds": elapsed,
            "simulation_backend": task.backend.sim_backend,
            "render_backend": task.backend.render_backend,
            "platform": sys.platform,
            "versions": {name: version(name) for name in (
                "mani-skill-nightly", "sapien", "torch", "tqdm", "imageio",
            )},
        }
        output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Saved {output} ({step + 2} frames at {fps} fps)")
        print(f"Task success: {success}; rollout + encoding: {elapsed:.2f}s")
        return metadata
    finally:
        env.close()
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main():
    args = parse_args()
    try:
        run(args)
    except (ImportError, RuntimeError, ValueError, OSError) as error:
        raise SystemExit(f"Simulation demo failed: {error}") from error


if __name__ == "__main__":
    main()
