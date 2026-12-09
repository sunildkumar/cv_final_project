"""Pinned Linux/CUDA adapter; inference follows LeRobot's evaluated policy path.

This module is deliberately not imported by CPU dataset/collection utilities.
"""

from contextlib import nullcontext
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np

from .collection import digest, perturb_action
from .server import configure_libero, ensure_assets, preflight


def select_pi0_action(policy, observation, sampling_scale, draw_hashes):
    """Scale the native flow initial condition only when LeRobot refills its queue."""
    if sampling_scale is None:
        return policy.select_action(observation)
    if not np.isfinite(sampling_scale) or sampling_scale <= 0:
        raise ValueError("sampling_scale must be finite and positive")
    if policy._action_queue:
        return policy.select_action(observation)
    state = observation["observation.state"]
    shape = (state.shape[0], policy.config.chunk_size, policy.config.max_action_dim)
    draw = policy.model.sample_noise(shape, state.device)
    # Record unscaled draws so paired attempts can verify their common prefix.
    draw_hashes.append(hashlib.sha256(draw.detach().cpu().numpy().tobytes()).hexdigest())
    return policy.select_action(observation, noise=draw * sampling_scale)


class LiberoRuntime:
    def __init__(self, plan, output, task_id, *, random_scenes=False):
        import torch
        from huggingface_hub import snapshot_download

        self.plan = plan
        self.task_id = task_id
        self.env = None
        repo_root = Path(__file__).resolve().parents[3]
        git_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo_root, text=True).strip()
        changes = subprocess.check_output(["git", "diff", "HEAD", "--name-only"], cwd=repo_root, text=True).splitlines()
        untracked_code = subprocess.check_output(
            ["git", "ls-files", "--others", "--exclude-standard", "src", "server", "configs"],
            cwd=repo_root, text=True).splitlines()
        if any(p != ".DS_Store" for p in changes) or untracked_code:
            raise RuntimeError("commit implementation changes before running collection")
        environment = preflight(require_cuda=True)
        if torch.cuda.device_count() != 1:
            raise RuntimeError("expose exactly one leased GPU using CUDA_VISIBLE_DEVICES")
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        # Each invocation owns its asset/config resolution directory.
        import tempfile
        runtime_dir = Path(tempfile.mkdtemp(prefix=f"runtime-task-{task_id:02d}-", dir=output))
        configure_libero(runtime_dir)
        assets = ensure_assets(runtime_dir, plan.assets_revision)
        policy_path = snapshot_download(plan.policy_id, revision=plan.policy_revision)

        from lerobot.configs import PreTrainedConfig
        from lerobot.envs import make_env, make_env_pre_post_processors, close_envs
        from lerobot.envs.configs import LiberoEnvConfig
        from lerobot.envs.factory import descriptor_features
        from lerobot.envs.utils import validate_checkpoint
        from lerobot.policies import make_policy, make_pre_post_processors
        # Register the one supported policy family without loading other optional policies.
        from lerobot.policies.pi0.configuration_pi0 import PI0Config  # noqa: F401

        cfg = PreTrainedConfig.from_pretrained(policy_path)
        if cfg.type != "pi0":
            raise ValueError("this adapter supports the pinned pi0 LIBERO checkpoint only")
        cfg.device = "cuda"
        cfg.pretrained_path = Path(policy_path)
        cfg.pretrained_revision = plan.policy_revision
        env_cfg = LiberoEnvConfig(task=plan.suite, task_ids=[task_id], fps=plan.fps,
                                  observation_height=256, observation_width=256,
                                  init_states=not random_scenes, hard_reset=True, control_mode="relative")
        self.envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
        self.env = self.envs[plan.suite][task_id]
        self._close_envs = close_envs
        try:
            if not self.env.metadata.get("canonical_observations"):
                raise RuntimeError("pinned canonical simulator API required")
            env_cfg.features = descriptor_features(self.env.descriptor)
            self.env_pre, self.env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
            validate_checkpoint(self.env.descriptor, cfg, {}, env_preprocessor=self.env_pre,
                                env_postprocessor=self.env_post)
            self.policy = make_policy(cfg=cfg, env_cfg=env_cfg, rename_map={}).eval()
            self.pre, self.post = make_pre_post_processors(
                policy_cfg=cfg, pretrained_path=cfg.pretrained_path,
                pretrained_revision=cfg.pretrained_revision,
                preprocessor_overrides={"device_processor": {"device": "cuda"},
                                        "rename_observations_processor": {"rename_map": {}}})
            from libero.libero import benchmark, get_libero_path
            from lerobot.sim.integrations.libero import get_task_init_states
            suite = benchmark.get_benchmark_dict()[plan.suite](task_order_index=0)
            task = suite.get_task(task_id)
            self.task = task.language
            self.num_init_states = len(get_task_init_states(suite, task_id))
            bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            self.task_bddl_sha256 = digest(bddl)
            from importlib.metadata import version
            self.provenance = {"git_commit": git_commit, "environment": environment,
                               "server_lock_sha256": digest(repo_root / "server/uv.lock"),
                               "packages": {name: version(name) for name in
                                            ("numpy", "av", "transformers", "huggingface-hub")},
                               "policy_id": plan.policy_id, "policy_revision": plan.policy_revision,
                               "assets": {k: assets[k] for k in ("repo_id", "revision")},
                               "camera": "observation.images.image", "orientation": "canonical LeRobot RGB; raw LIBERO rotated 180 degrees",
                               "init_states": ("seeded BDDL placements" if random_scenes else
                                               "benchmark states, sequential per task, wrapping modulo state count; resume replays resets"),
                               "fps": plan.fps, "timestamp_source": "control step index / fps"}
        except BaseException:
            self.close()
            raise

    def init_state_index(self, attempt):
        return {"index": attempt % self.num_init_states, "count": self.num_init_states,
                "task_bddl_sha256": self.task_bddl_sha256}

    def skip_reset(self, seed):
        self.env.reset(seed=[seed])

    @staticmethod
    def _frame(observation):
        frame = np.asarray(observation["observation.images.image"])
        if frame.ndim != 4 or frame.shape[0] != 1 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
            raise RuntimeError("canonical camera must be batched uint8 NHWC RGB")
        return np.array(frame[0], copy=True)

    def run(self, seed, mode, start_step, *, scene_seed=None, snapshot=None, noise_seed=None, noise_std=None,
            sampling_scale=None, bounds=None, native_index=None, continuation_steps=0,
            scene_sampler=None, post_native=None):
        import torch
        from lerobot.envs.utils import prepare_canonical_observation
        from lerobot.processor import bind_relative_anchor, policy_output_to_transition, transition_to_policy_action
        from lerobot.utils.random_utils import set_seed

        if post_native is not None and (native_index is None or continuation_steps):
            raise ValueError("post-native callback requires native observer and its own budget")
        if scene_sampler is not None and scene_seed is None:
            raise ValueError("scene sampler requires a scene seed")
        set_seed(seed)
        rng = np.random.default_rng(seed if noise_seed is None else noise_seed)
        self.policy.reset()
        for processor in (self.pre, self.post, self.env_pre, self.env_post):
            processor.reset()
        bind_relative_anchor(self.policy, self.pre)
        reset_seed = seed if scene_seed is None else scene_seed
        if scene_seed is not None:
            set_seed(reset_seed)
        if native_index is not None:
            self.env._envs[0].unwrapped.init_state_id = native_index
        raw, reset_info = self.env.reset(seed=[reset_seed])
        initial = {}
        if scene_seed is not None:
            # Pinned synchronous LocalVectorEnv wraps one in-process LiberoEnv.
            wrapper = self.env._envs[0].unwrapped
            simulator = wrapper._env
            model = simulator.sim.model
            if not snapshot.exists():
                if scene_sampler is not None:
                    scene_sampler(simulator, scene_seed, snapshot.with_name("scene.json"))
                elif bounds is not None:
                    from .task3_scenes import sample_scene
                    sample_scene(simulator, bounds, scene_seed, snapshot.with_name("scene.json"))
                # The flattened state omits fixed fixture placements.
                temporary = snapshot.with_suffix(".tmp.npz")
                np.savez(temporary, state=simulator.get_sim_state(),
                         body_pos=model.body_pos, body_quat=model.body_quat)
                temporary.replace(snapshot)
            with np.load(snapshot, allow_pickle=False) as saved:
                model.body_pos[:] = saved["body_pos"]
                model.body_quat[:] = saved["body_quat"]
                restored = simulator.set_init_state(saved["state"])
            if bounds is not None or scene_sampler is not None:
                simulator.sim.data._data.qacc_warmstart[:] = 0
                controller = simulator.robots[0].controller
                controller.update(force=True)
                controller.reset_goal()
            canonical = self.env._canonical_observation(wrapper._format_raw_obs(restored))
            raw = {key: np.expand_dims(value, 0) for key, value in canonical.items()}
            state = np.array(simulator.get_sim_state(), copy=True)
            if not np.isfinite(state).all() or simulator.check_success():
                raise RuntimeError("invalid randomized initial state")
            initial["initial_state"] = state
            set_seed(seed)
        if bool(np.asarray(reset_info.get("is_success", [False]))[0]):
            raise RuntimeError("initially successful episode is unsuitable for prospective labels")
        draws = []
        if sampling_scale is not None:
            initial["sampling_noise_sha256"] = draws
        observer = None
        if native_index is not None:
            from .three_pilot import Observer, validate_observables
            observer = Observer(self.env._envs[0].unwrapped._env)
        elif bounds is not None:
            from .task3_observables import Observer, validate_observables
            observer = Observer(simulator)
        frames = [self._frame(raw)]
        actions, proposed, success, rewards, terminated, truncated = [], [], [], [], [], []
        limit = min(self.plan.max_steps, self.env.call("_max_episode_steps")[0])
        native = None
        native_end = None
        def pack(metadata):
            return {**metadata, "frames": np.asarray(frames), "actions": np.asarray(actions),
                    "proposed_actions": np.asarray(proposed), "success": np.asarray(success, dtype=bool),
                    "rewards": np.asarray(rewards), "terminated": terminated, "truncated": truncated}

        # The callback owns the extension budget. A hard cap still bounds malformed callers.
        max_steps = limit + (200 if post_native is not None else continuation_steps)
        for step in range(max_steps):
            observation = prepare_canonical_observation(raw)
            observation["task"] = list(self.env.call("task_description"))
            observation = self.pre(self.env_pre(observation))
            amp = torch.autocast(device_type="cuda") if self.policy.config.use_amp else nullcontext()
            with torch.inference_mode(), amp:
                selected = select_pi0_action(self.policy, observation, sampling_scale, draws)
                action = transition_to_policy_action(policy_output_to_transition(selected))
            action = self.env_post({"action": self.post(action)})["action"].detach().cpu().numpy()
            executed = perturb_action(action, mode=mode, step=step, start_step=start_step,
                                      noise_std=self.plan.noise_std if noise_std is None else noise_std, rng=rng,
                                      preserve_gripper=scene_seed is not None or native_index is not None)
            if not self.env.single_action_space.contains(executed[0]):
                raise RuntimeError("postprocessed action outside simulator bounds")
            if native is None and native_end is None:
                raw, reward, term, trunc, info = self.env.step(executed)
            else:
                # Step the same simulator directly, bypassing vector auto-reset.
                obs, r, done, cut, details = wrapper.step(executed[0])
                raw = {k: np.expand_dims(v, 0) for k, v in self.env._canonical_observation(obs).items()}
                reward, term, trunc, info = [r], [done], [cut], {"is_success": [details["is_success"]]}
            if observer is not None:
                observer.capture()
            # Pinned LocalVectorEnv never autoresets and exposes this key every step.
            if "is_success" not in info:
                raise RuntimeError("simulator did not expose a success predicate")
            ok = bool(np.asarray(info["is_success"])[0])
            frames.append(self._frame(raw))
            actions.append(executed[0])
            proposed.append(action[0])
            success.append(ok)
            rewards.append(float(reward[0]))
            terminated.append(bool(term[0]))
            truncated.append(bool(trunc[0]))
            if post_native is not None:
                if native_end is None and (ok or term[0] or trunc[0] or step + 1 == limit):
                    native_end = step + 1
                    wrapper = self.env._envs[0].unwrapped
                if native_end is not None and post_native(observer.rows, native_end):
                    break
                continue
            if native is not None:
                if len(actions) == continuation_steps:
                    break
                continue
            if ok and continuation_steps:
                arrays = observer.arrays()
                validate_observables(arrays, success)
                native = pack(dict(initial, observables=arrays, observer_seconds=observer.seconds,
                                   sampling_noise_sha256=list(draws)))
                wrapper = self.env._envs[0].unwrapped
                observer = Observer(wrapper._env)
                frames = [frames[-1]]
                actions, proposed, success, rewards, terminated, truncated = [], [], [], [], [], []
                draws = []
                continue
            if ok or term[0] or trunc[0] or step + 1 == limit:
                break
        if native is not None:
            native["continuation"] = pack(dict(observables=observer.arrays(), sampling_noise_sha256=draws))
            return native
        if observer is not None:
            arrays = observer.arrays()
            validate_observables(arrays, success)
            initial.update(observables=arrays, observer_seconds=observer.seconds)
        if post_native is not None:
            if native_end is None or not post_native(observer.rows, native_end):
                raise RuntimeError("post-native policy exceeded the hard limit")
            initial["native_end_frame"] = native_end
        return pack(initial)

    def close(self):
        if self.env is not None:
            self._close_envs(self.envs)
            self.env = None
