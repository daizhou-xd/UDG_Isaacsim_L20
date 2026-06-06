#!/usr/bin/env python

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import yaml

from algorithms.rl.ppo import ActorCritic, PPO


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEXGRASP_ROOT = Path(__file__).resolve().parent


class IsaacSimVecEnv:
    def __init__(
        self,
        env,
        rl_device: str,
        seed: int,
        clip_observations: float = 5.0,
        clip_actions: float = 1.0,
        enable_viewer_render: bool = False,
    ):
        from gymnasium import spaces

        self.env = env
        self.rl_device = rl_device
        self.clip_obs = clip_observations
        self.clip_actions = clip_actions
        self.seed = seed
        self._reset_seed_pending = True
        self.enable_viewer_render = enable_viewer_render
        self._last_state_obs = None

        self.num_environments = int(getattr(self.env.unwrapped, "num_envs"))
        obs_dim = int(self.env.observation_space.shape[-1])
        action_dim = int(self.env.action_space.shape[-1])
        state_dim = int(getattr(self.env.unwrapped.cfg, "state_space", 0) or 0)

        self.num_agents = 1
        self.num_observations = obs_dim
        self.num_states = state_dim
        self.num_actions = action_dim

        self.obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.state_space = spaces.Box(low=-np.inf, high=np.inf, shape=(state_dim,), dtype=np.float32)
        self.act_space = spaces.Box(low=-1.0, high=1.0, shape=(action_dim,), dtype=np.float32)

        self.task = SimpleNamespace(
            cfg={"seed": seed},
            max_episode_length=int(self.env.unwrapped.max_episode_length),
            random_time=True,
            successes=getattr(self.env.unwrapped, "successes", torch.zeros(self.num_environments, device=self.rl_device)),
        )

    def _extract_policy_obs(self, observations):
        policy_obs = observations["policy"]
        critic_obs = observations.get("critic")
        if critic_obs is not None:
            self._last_state_obs = torch.clamp(critic_obs, -self.clip_obs, self.clip_obs).to(self.rl_device)
        elif self.num_states == 0:
            self._last_state_obs = torch.empty((self.num_envs, 0), dtype=torch.float32, device=self.rl_device)
        return torch.clamp(policy_obs, -self.clip_obs, self.clip_obs).to(self.rl_device)

    def _normalize_extras(self, extras):
        if not isinstance(extras, dict):
            return {}
        if "log" in extras and isinstance(extras["log"], dict):
            flat = {}
            for key, value in extras["log"].items():
                if torch.is_tensor(value):
                    flat[key] = value
            if flat:
                return flat
        flat = {}
        for key, value in extras.items():
            if torch.is_tensor(value):
                flat[key] = value
        return flat

    def get_state(self):
        if self._last_state_obs is None:
            return torch.empty((self.num_envs, 0), dtype=torch.float32, device=self.rl_device)
        return self._last_state_obs

    def reset(self):
        observations, _ = self.env.reset()
        self._reset_seed_pending = False
        return self._extract_policy_obs(observations)

    def step(self, actions, id=0):
        del id
        clipped_actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)
        observations, rewards, terminated, truncated, extras = self.env.step(clipped_actions)
        if self.enable_viewer_render:
            self.env.render()
        dones = torch.logical_or(terminated, truncated).to(torch.uint8)
        return (
            self._extract_policy_obs(observations),
            rewards.to(self.rl_device),
            dones.to(self.rl_device),
            self._normalize_extras(extras),
        )

    def close(self):
        self.env.close()

    def get_number_of_agents(self):
        return self.num_agents

    @property
    def observation_space(self):
        return self.obs_space

    @property
    def action_space(self):
        return self.act_space

    @property
    def num_envs(self):
        return self.num_environments

    @property
    def num_acts(self):
        return self.num_actions

    @property
    def num_obs(self):
        return self.num_observations


def parse_args():
    parser = argparse.ArgumentParser(description="Run the repo PPO implementation on an Isaac Sim / Isaac Lab task.")
    parser.add_argument("--config", type=str, default="cfg/ppo_isaacsim_cartpole.yaml")
    parser.add_argument("--task", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_envs", type=int, default=None)
    parser.add_argument("--sim_device", type=str, default="cuda:0")
    parser.add_argument("--rl_device", type=str, default="cuda:0")
    parser.add_argument("--max_iterations", type=int, default=None)
    parser.add_argument("--logdir", type=str, default=None)
    parser.add_argument("--headless", action="store_true", default=False)
    parser.add_argument("--rendering_mode", type=str, default=None)
    parser.add_argument("--test", action="store_true", default=False)
    parser.add_argument(
        "--test_steps",
        type=int,
        default=200,
        help="Number of environment steps to run in test mode before exiting.",
    )
    parser.add_argument("--vision", action="store_true", default=False)
    parser.add_argument("--backbone_type", type=str, default=None)
    parser.add_argument("--model_dir", type=str, default="")
    parser.add_argument(
        "--resume",
        type=str,
        default="",
        help="Resume training from checkpoint. Accepts an absolute/relative path, an iteration number, or 'latest'.",
    )
    return parser.parse_args()


def load_config(config_path: str):
    config_file = DEXGRASP_ROOT / config_path
    with open(config_file, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def deep_merge_dict(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge_dict(merged[key], value)
        else:
            merged[key] = value
    return merged


def set_seed(seed: int):
    if seed < 0:
        seed = 42
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return seed


def generate_metrics_svg(log_dir: str):
    metrics_csv = Path(log_dir) / "metrics.csv"
    if not metrics_csv.exists():
        return
    subprocess.run(
        [sys.executable, str(DEXGRASP_ROOT / "script" / "plot_ppo_metrics.py"), str(metrics_csv)],
        check=True,
    )


def _resolve_existing_path(path_spec: str) -> Path | None:
    candidate = Path(path_spec).expanduser()
    if candidate.is_absolute() and candidate.exists():
        return candidate.resolve()

    for root in (Path.cwd(), DEXGRASP_ROOT, PROJECT_ROOT):
        resolved = (root / candidate).resolve()
        if resolved.exists():
            return resolved
    return None


def _find_latest_checkpoint(log_dir: str) -> Path:
    checkpoint_re = re.compile(r"model_(\d+)\.pt$")
    checkpoint_paths: list[tuple[int, float, Path]] = []
    for path in Path(log_dir).glob("model_*.pt"):
        match = checkpoint_re.match(path.name)
        if not match:
            continue
        checkpoint_paths.append((int(match.group(1)), path.stat().st_mtime, path))
    if not checkpoint_paths:
        raise FileNotFoundError(f"No model_*.pt checkpoint found under: {log_dir}")
    checkpoint_paths.sort(key=lambda item: (item[0], item[1]))
    return checkpoint_paths[-1][2].resolve()


def resolve_checkpoint_spec(spec: str, log_dir: str) -> str:
    normalized = spec.strip()
    if not normalized:
        raise ValueError("Checkpoint spec cannot be empty")

    if normalized.lower() in {"latest", "last"}:
        return str(_find_latest_checkpoint(log_dir))

    if normalized.isdigit():
        checkpoint = Path(log_dir) / f"model_{int(normalized)}.pt"
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint iteration {normalized} does not exist at: {checkpoint}")
        return str(checkpoint.resolve())

    resolved = _resolve_existing_path(normalized)
    if resolved is None:
        raise FileNotFoundError(f"Checkpoint path does not exist: {spec}")
    return str(resolved)


def main():
    args = parse_args()
    cfg = load_config(args.config)

    task_name = args.task or cfg["task"]
    seed = set_seed(args.seed if args.seed is not None else int(cfg.get("seed", -1)))
    num_envs = args.num_envs if args.num_envs is not None else int(cfg["env"]["numEnvs"])
    log_root = args.logdir or cfg.get("logdir", "logs/ppo_isaacsim_cartpole")
    log_dir = os.path.realpath(f"{log_root}_seed{seed}")

    clip_observations = float(cfg.get("clip_observations", 5.0))
    clip_actions = float(cfg.get("clip_actions", 1.0))
    policy_cfg = cfg["policy"]
    learn_cfg = cfg["learn"]
    cfg_model_dir = str(cfg.get("model_dir", "")).strip()
    vision_cfg = cfg.get("vision", {}) if isinstance(cfg.get("vision", {}), dict) else {}
    is_vision = bool(args.vision or vision_cfg.get("enabled", False))
    vision_backend = str(
        os.environ.get("DEXGRASP_ISAACSIM_VISION_BACKEND", vision_cfg.get("backend", "rtx"))
    ).strip().lower()
    if vision_backend not in {"rtx", "proxy"}:
        raise ValueError(f"Unsupported vision backend: {vision_backend}. Expected one of ['rtx', 'proxy'].")
    vision_uses_cameras = bool(is_vision and vision_backend == "rtx")

    max_iterations = args.max_iterations if args.max_iterations is not None else int(learn_cfg["max_iterations"])
    if is_vision and task_name != "UniDexGrasp-L20-State-Direct-v0":
        raise ValueError("Isaac Sim vision PPO path is currently only implemented for UniDexGrasp-L20-State-Direct-v0")

    from isaaclab.app import AppLauncher

    launcher_kwargs = {"headless": args.headless, "enable_cameras": vision_uses_cameras}
    if is_vision and vision_uses_cameras:
        default_kit_args = (
            "--/rtx/post/dlss/execMode=0 "
            "--/rtx-transient/dldenoiser/enabled=0 "
            "--/rtx-transient/dlssg/enabled=0"
        )
        cfg_kit_args = str(vision_cfg.get("kit_args", "")).strip()
        env_kit_args = str(os.environ.get("DEXGRASP_ISAACSIM_VISION_KIT_ARGS", "")).strip()
        kit_args = " ".join(arg for arg in [default_kit_args, cfg_kit_args, env_kit_args] if arg).strip()
        if kit_args:
            launcher_kwargs["kit_args"] = kit_args
        launcher_kwargs["rendering_mode"] = (
            args.rendering_mode
            or str(vision_cfg.get("rendering_mode", os.environ.get("DEXGRASP_ISAACSIM_RENDERING_MODE", "performance")))
        )
    elif not args.headless:
        launcher_kwargs["rendering_mode"] = args.rendering_mode or "performance"
    app_launcher = AppLauncher(**launcher_kwargs)
    simulation_app = app_launcher.app

    env = None
    raw_env = None
    try:
        use_fabric = None if args.headless else False
        render_mode = "human" if not args.headless else None

        if task_name == "UniDexGrasp-L20-State-Direct-v0":
            from unidex_isaacsim import UniDexGraspL20Env, build_unidexgrasp_l20_env_cfg

            legacy_cfg_path = cfg.get("legacy_task_config", "cfg/shadow_hand_grasp.yaml")
            legacy_cfg = load_config(legacy_cfg_path)
            legacy_cfg_overrides = cfg.get("legacy_task_overrides")
            if legacy_cfg_overrides:
                legacy_cfg = deep_merge_dict(legacy_cfg, legacy_cfg_overrides)

            env_cfg = build_unidexgrasp_l20_env_cfg(
                legacy_cfg=legacy_cfg,
                num_envs=num_envs,
                device=args.sim_device,
                seed=seed,
                use_fabric=use_fabric,
            )
            if not args.headless:
                env_cfg.scene.clone_in_fabric = False
            if is_vision:
                env_cfg.vision_enabled = True
                env_cfg.vision_backend = vision_backend
                env_cfg.vision_num_downsample = int(vision_cfg.get("num_downsample", env_cfg.vision_num_downsample))
                env_cfg.vision_num_each_point = int(vision_cfg.get("num_each_point", env_cfg.vision_num_each_point))
                env_cfg.vision_num_hand_points = int(
                    vision_cfg.get("num_hand_points", env_cfg.vision_num_hand_points)
                )
                env_cfg.vision_num_presample = int(vision_cfg.get("num_presample", env_cfg.vision_num_presample))
                env_cfg.vision_camera_width = int(vision_cfg.get("camera_width", env_cfg.vision_camera_width))
                env_cfg.vision_camera_height = int(vision_cfg.get("camera_height", env_cfg.vision_camera_height))
                max_cameras = int(vision_cfg.get("max_cameras", 0) or 0)
                if max_cameras > 0:
                    env_cfg.vision_camera_eye = tuple(env_cfg.vision_camera_eye[:max_cameras])
                    env_cfg.vision_camera_lookat = tuple(env_cfg.vision_camera_lookat[:max_cameras])
                if len(env_cfg.vision_camera_eye) != len(env_cfg.vision_camera_lookat):
                    raise ValueError(
                        "Vision camera eye/lookat mismatch after applying runtime overrides: "
                        f"{len(env_cfg.vision_camera_eye)} vs {len(env_cfg.vision_camera_lookat)}"
                    )
                env_cfg.observation_space = (
                    int(env_cfg.vision_obs_start)
                    + int(env_cfg.vision_num_downsample) * int(env_cfg.vision_num_each_point)
                    + 2 * int(env_cfg.vision_num_downsample)
                )
                env_cfg.state_space = env_cfg.observation_space if env_cfg.asymmetric_observations else 0
                if args.backbone_type is not None:
                    policy_cfg["backbone_type"] = args.backbone_type
                if not policy_cfg.get("backbone_type"):
                    policy_cfg["backbone_type"] = "pn"
                policy_cfg["base_num_obs"] = int(env_cfg.vision_obs_start)
            print(
                "[UniDexGrasp IsaacSim] robot_urdf=%s variants=%d obs_dim=%d action_dim=%d vision=%s backend=%s backbone=%s"
                % (
                    env_cfg.robot_urdf_path,
                    len(env_cfg.object_entries or []),
                    int(env_cfg.observation_space),
                    int(env_cfg.action_space),
                    str(is_vision),
                    vision_backend,
                    str(policy_cfg.get("backbone_type")),
                ),
                flush=True,
            )
            raw_env = UniDexGraspL20Env(env_cfg, render_mode=render_mode)
        else:
            import gymnasium as gym
            import isaaclab_tasks
            from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

            env_cfg = parse_env_cfg(task_name, device=args.sim_device, num_envs=num_envs, use_fabric=use_fabric)
            if hasattr(env_cfg, "seed"):
                env_cfg.seed = seed
            if not args.headless and hasattr(env_cfg, "scene") and hasattr(env_cfg.scene, "clone_in_fabric"):
                env_cfg.scene.clone_in_fabric = False
            raw_env = gym.make(task_name, cfg=env_cfg, render_mode=render_mode)

        env = IsaacSimVecEnv(
            raw_env,
            rl_device=args.rl_device,
            seed=seed,
            clip_observations=clip_observations,
            clip_actions=clip_actions,
            enable_viewer_render=not args.headless,
        )
        print("[UniDexGrasp IsaacSim] Environment wrapper initialized.", flush=True)

        os.makedirs(log_dir, exist_ok=True)

        ppo = PPO(
            vec_env=env,
            actor_critic_class=ActorCritic,
            num_transitions_per_env=int(learn_cfg["nsteps"]),
            num_learning_epochs=int(learn_cfg["noptepochs"]),
            num_mini_batches=int(learn_cfg["nminibatches"]),
            clip_param=float(learn_cfg["cliprange"]),
            gamma=float(learn_cfg["gamma"]),
            lam=float(learn_cfg["lam"]),
            init_noise_std=float(learn_cfg.get("init_noise_std", 0.3)),
            value_loss_coef=float(learn_cfg.get("value_loss_coef", 2.0)),
            entropy_coef=float(learn_cfg["ent_coef"]),
            learning_rate=float(learn_cfg["optim_stepsize"]),
            max_grad_norm=float(learn_cfg.get("max_grad_norm", 2.0)),
            use_clipped_value_loss=bool(learn_cfg.get("use_clipped_value_loss", True)),
            schedule=learn_cfg.get("schedule", "fixed"),
            desired_kl=learn_cfg.get("desired_kl", None),
            model_cfg=policy_cfg,
            device=args.rl_device,
            sampler=learn_cfg.get("sampler", "sequential"),
            log_dir=log_dir,
            is_testing=bool(args.test),
            print_log=bool(learn_cfg.get("print_log", True)),
            apply_reset=False,
            asymmetric=bool(learn_cfg.get("asymmetric", env.num_states > 0)),
            is_vision=is_vision,
            log_std_min=learn_cfg.get("log_std_min"),
            log_std_max=learn_cfg.get("log_std_max"),
            entropy_coef_final=learn_cfg.get("ent_coef_final"),
        )
        print("[UniDexGrasp IsaacSim] PPO initialized, starting training loop.", flush=True)
        if args.model_dir.strip() and args.resume.strip():
            raise ValueError("Specify only one of --model_dir and --resume")

        checkpoint_spec = ""
        if args.model_dir.strip():
            checkpoint_spec = args.model_dir.strip()
        elif args.resume.strip():
            checkpoint_spec = args.resume.strip()
        elif cfg_model_dir:
            checkpoint_spec = cfg_model_dir

        if checkpoint_spec:
            checkpoint_path = resolve_checkpoint_spec(checkpoint_spec, log_dir)
            if args.test:
                ppo.test(checkpoint_path)
            else:
                ppo.load(checkpoint_path)
            print(f"Loaded checkpoint: {checkpoint_path}", flush=True)
        elif args.test:
            raise ValueError("--test requires --model_dir, --resume, or config model_dir")

        ppo.run(
            num_learning_iterations=max_iterations,
            log_interval=int(learn_cfg.get("save_interval", 10)),
            test_steps=int(args.test_steps),
        )
        print("[UniDexGrasp IsaacSim] PPO run finished.", flush=True)
        if not args.test:
            generate_metrics_svg(log_dir)
        print(log_dir)
    finally:
        if env is not None:
            env.close()
        elif raw_env is not None:
            raw_env.close()
        simulation_app.close(wait_for_replicator=False)


if __name__ == "__main__":
    main()
