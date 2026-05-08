"""Treino do agente PPO para o ambiente CPP v4.

Subcomandos:
  train       -- treina um unico estagio (com --init opcional para transfer)
  curriculum  -- pipeline 5x5 -> 10x10 -> 20x20 com transfer entre estagios
  test        -- avalia um modelo (n episodios)
  run         -- renderiza um episodio
"""
from __future__ import annotations

import argparse
import os
from datetime import datetime

import gymnasium as gym
import numpy as np
import torch as th

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.env_checker import check_env  # noqa: F401
from stable_baselines3.common.logger import configure
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from grid_world_cpp_v4 import GridWorldCPPv4Env
from cpp_feature_extractor_v4 import CPPFeatureExtractorV4
from plasticity_callback import PlasticityCallback


class EntCoefScheduleCallback(BaseCallback):
    """Linear schedule de ent_coef ao longo da fase."""

    def __init__(self, ent_start: float, ent_end: float, total_steps: int,
                 verbose: int = 0):
        super().__init__(verbose)
        self.ent_start = ent_start
        self.ent_end = ent_end
        self.total_steps = max(1, total_steps)

    def _on_step(self) -> bool:
        progress = min(1.0, self.num_timesteps / self.total_steps)
        self.model.ent_coef = (self.ent_start
                               + (self.ent_end - self.ent_start) * progress)
        return True

    def _on_rollout_end(self) -> None:
        self.logger.record("train/ent_coef_scheduled", float(self.model.ent_coef))


ENV_ID = "gymnasium_env/GridWorldCPP-v4"
DATA_DIR = "data"
LOG_DIR = "log"


def _ensure_dirs() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(LOG_DIR, exist_ok=True)


def _register_env() -> None:
    try:
        gym.register(id=ENV_ID, entry_point=GridWorldCPPv4Env)
    except gym.error.Error:
        pass


# Defaults por tamanho (~12% obstaculos, max_steps ~ 4 * area)
SIZE_DEFAULTS = {
    5:  {"obs_quantity": 3,  "max_steps": 100},
    10: {"obs_quantity": 12, "max_steps": 600},
    20: {"obs_quantity": 50, "max_steps": 2400},
}


def _config_for_size(size: int) -> dict:
    if size in SIZE_DEFAULTS:
        return SIZE_DEFAULTS[size]
    free = size * size
    return {
        "obs_quantity": max(1, int(0.12 * free)),
        "max_steps": int(4 * free),
    }


def make_env(size: int, n_envs: int = 8, seed: int = 0,
             obs_quantity_range=None):
    cfg = _config_for_size(size)
    env_kwargs = dict(
        size=size,
        obs_quantity=cfg["obs_quantity"],
        max_steps=cfg["max_steps"],
        render_mode="rgb_array",
        obs_quantity_range=obs_quantity_range,
    )

    vec_cls = SubprocVecEnv if n_envs > 1 else DummyVecEnv
    # No Windows o SubprocVecEnv pode ter custo alto / problemas com pygame.
    # Usar DummyVecEnv como fallback robusto.
    if os.name == "nt":
        vec_cls = DummyVecEnv

    def make_one(rank: int):
        def _init():
            env = GridWorldCPPv4Env(**env_kwargs)
            env = Monitor(env)
            env.reset(seed=seed + rank)
            return env
        return _init

    return vec_cls([make_one(i) for i in range(n_envs)])


def _linear_schedule(initial: float):
    def schedule(progress_remaining: float) -> float:
        return initial * progress_remaining
    return schedule


def _ppo_kwargs(features_dim: int = 128) -> dict:
    return dict(
        learning_rate=_linear_schedule(3e-4),
        n_steps=1024,
        batch_size=256,
        n_epochs=10,
        gamma=0.995,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.02,
        vf_coef=0.5,
        max_grad_norm=0.5,
        device="cpu",
        policy_kwargs=dict(
            features_extractor_class=CPPFeatureExtractorV4,
            features_extractor_kwargs=dict(features_dim=features_dim),
            net_arch=dict(pi=[64, 64], vf=[64, 64]),
            optimizer_class=th.optim.AdamW,
            optimizer_kwargs=dict(weight_decay=1e-4),
        ),
    )


def _model_tag(size: int, total_steps: int, suffix: str = "") -> str:
    cfg = _config_for_size(size)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"ppo_cpp_v4_{size}_{cfg['obs_quantity']}_{cfg['max_steps']}_{total_steps}_{ts}"
    if suffix:
        name = f"{name}_{suffix}"
    return name


def _reset_value_head(model: PPO) -> None:
    """Reinicializa apenas o value head; preserva policy."""
    head = model.policy.value_net
    th.nn.init.orthogonal_(head.weight, gain=1.0)
    th.nn.init.zeros_(head.bias)


def train_stage(
    size: int,
    total_steps: int,
    init_model: str | None = None,
    n_envs: int = 8,
    ent_coef: float | None = None,
    ent_coef_end: float | None = None,
    seed: int = 0,
    suffix: str = "",
    reset_value_head: bool = False,
    plasticity_log_freq: int = 5,
    features_dim: int = 128,
    obs_quantity_range=None,
    checkpoint_freq: int = 1_000_000,
) -> str:
    """Treina um estagio do curriculum. Retorna o caminho do modelo salvo."""
    _ensure_dirs()
    _register_env()

    print(f"\n=== Training stage: size={size}, steps={total_steps:,}, "
          f"init={init_model or 'scratch'}, features_dim={features_dim}, "
          f"obs_range={obs_quantity_range} ===")
    env = make_env(size, n_envs=n_envs, seed=seed,
                   obs_quantity_range=obs_quantity_range)

    kwargs = _ppo_kwargs(features_dim=features_dim)
    if ent_coef is not None:
        kwargs["ent_coef"] = ent_coef

    if init_model is None:
        model = PPO("MultiInputPolicy", env, verbose=1, **kwargs)
    else:
        print(f"Loading weights from {init_model}")
        model = PPO.load(
            init_model,
            env=env,
            device="cpu",
            custom_objects={
                "learning_rate": kwargs["learning_rate"],
                "clip_range": kwargs["clip_range"],
                "observation_space": env.observation_space,
            },
        )
        if ent_coef is not None:
            model.ent_coef = ent_coef
        if reset_value_head:
            print("Resetting value head")
            _reset_value_head(model)

    tag = _model_tag(size, total_steps, suffix=suffix)
    log_path = os.path.join(LOG_DIR, tag)
    new_logger = configure(log_path, ["stdout", "csv", "tensorboard"])
    model.set_logger(new_logger)

    callbacks = [PlasticityCallback(log_freq=plasticity_log_freq)]
    if ent_coef_end is not None and ent_coef is not None:
        callbacks.append(EntCoefScheduleCallback(
            ent_start=ent_coef, ent_end=ent_coef_end, total_steps=total_steps))
        print(f"Entropy schedule: {ent_coef:.4f} -> {ent_coef_end:.4f}")

    # CheckpointCallback: salva periodicamente para sobreviver a crashes.
    # save_freq da SB3 e em "calls a _on_step", uma por step da vec env;
    # com n_envs envs paralelos, total_timesteps por save = save_freq * n_envs.
    if checkpoint_freq > 0:
        ckpt_dir = os.path.join(DATA_DIR, "checkpoints", tag)
        os.makedirs(ckpt_dir, exist_ok=True)
        save_freq = max(1, checkpoint_freq // max(1, n_envs))
        callbacks.append(CheckpointCallback(
            save_freq=save_freq,
            save_path=ckpt_dir,
            name_prefix="ckpt",
            save_replay_buffer=False,
            save_vecnormalize=False,
        ))
        print(f"Checkpointing every ~{checkpoint_freq:,} timesteps -> {ckpt_dir}")

    model.learn(total_timesteps=total_steps, progress_bar=False,
                callback=callbacks)

    model_path = os.path.join(DATA_DIR, f"{tag}.zip")
    model.save(model_path)
    env.close()
    print(f"Saved model -> {model_path}")
    print(f"Logs        -> {log_path}")
    return model_path


def cmd_train(args):
    train_stage(
        size=args.size,
        total_steps=args.steps,
        init_model=args.init,
        n_envs=args.n_envs,
        ent_coef=args.ent_coef,
        seed=args.seed,
        reset_value_head=getattr(args, "reset_value_head", False),
        features_dim=args.features_dim,
        checkpoint_freq=args.checkpoint_freq,
    )


def cmd_curriculum(args):
    """5x5 -> 10x10 -> 20x20 com transfer e value-head reset entre estagios."""
    m = args.total_multiplier
    seed = args.seed
    reset_vh = not args.no_reset_value_head
    features_dim = args.features_dim

    obs_range_stage3 = None if args.no_obstacle_random else (40, 60)
    ckpt_freq = args.checkpoint_freq

    p1 = train_stage(size=5,  total_steps=int(1_000_000 * m), n_envs=args.n_envs,
                     ent_coef=0.05, ent_coef_end=0.02,
                     seed=seed,        suffix="stage1",
                     features_dim=features_dim,
                     checkpoint_freq=ckpt_freq)
    p2 = train_stage(size=10, total_steps=int(4_000_000 * m), n_envs=args.n_envs,
                     init_model=p1, ent_coef=0.03, ent_coef_end=0.015,
                     seed=seed + 1, suffix="stage2",
                     reset_value_head=reset_vh,
                     features_dim=features_dim,
                     checkpoint_freq=ckpt_freq)
    p3 = train_stage(size=20, total_steps=int(4_000_000 * m), n_envs=args.n_envs,
                     init_model=p2, ent_coef=0.02, ent_coef_end=0.01,
                     seed=seed + 2, suffix="stage3",
                     reset_value_head=reset_vh,
                     features_dim=features_dim,
                     obs_quantity_range=obs_range_stage3,
                     checkpoint_freq=ckpt_freq)

    print("\n=== Curriculum complete ===")
    print(f"Stage 1 (5x5)   : {p1}")
    print(f"Stage 2 (10x10) : {p2}")
    print(f"Stage 3 (20x20) : {p3}")


def cmd_no_curriculum(args):
    """20x20 from-scratch -- sanity check de que o transfer ajuda."""
    m = args.total_multiplier
    total = int(13_000_000 * m)
    p = train_stage(size=20, total_steps=total, n_envs=args.n_envs,
                    ent_coef=0.015, seed=args.seed, suffix="from_scratch",
                    features_dim=args.features_dim,
                    checkpoint_freq=args.checkpoint_freq)
    print(f"\n=== From-scratch 20x20 complete: {p} ===")


def _resolve_model_path(model_arg: str) -> str:
    if os.path.isfile(model_arg):
        return model_arg
    cand = os.path.join(DATA_DIR, model_arg)
    if os.path.isfile(cand):
        return cand
    cand_zip = cand + ".zip" if not cand.endswith(".zip") else cand
    if os.path.isfile(cand_zip):
        return cand_zip
    raise FileNotFoundError(f"Could not locate model: {model_arg}")


def cmd_test(args):
    _register_env()
    model_path = _resolve_model_path(args.model)
    print(f"Loading model: {model_path}")

    cfg = _config_for_size(args.size)
    env = GridWorldCPPv4Env(
        size=args.size,
        obs_quantity=cfg["obs_quantity"],
        max_steps=cfg["max_steps"],
        render_mode="rgb_array",
    )
    model = PPO.load(
        model_path, device="cpu",
        custom_objects={"observation_space": env.observation_space},
    )

    full_count = 0
    coverages = []
    steps_list = []
    rng_seed = args.seed

    for i in range(args.episodes):
        obs, info = env.reset(seed=rng_seed + i)
        terminated = truncated = False
        steps = 0
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=args.deterministic)
            obs, _, terminated, truncated, info = env.step(int(action))
            steps += 1

        coverages.append(info["coverage"])
        steps_list.append(steps)
        if terminated and not truncated:
            full_count += 1

    full_rate = 100 * full_count / args.episodes
    print(f"\n--- Test (size={args.size}, {args.episodes} eps) ---")
    print(f"Full coverage rate : {full_rate:.2f}% ({full_count}/{args.episodes})")
    print(f"Average coverage   : {100*np.mean(coverages):.2f}% "
          f"(std {100*np.std(coverages):.2f}%, "
          f"min {100*np.min(coverages):.2f}%, max {100*np.max(coverages):.2f}%)")
    print(f"Average steps      : {np.mean(steps_list):.1f} "
          f"(std {np.std(steps_list):.1f}, min {np.min(steps_list)}, "
          f"max {np.max(steps_list)})")


def cmd_run(args):
    _register_env()
    model_path = _resolve_model_path(args.model)
    print(f"Loading model: {model_path}")

    cfg = _config_for_size(args.size)
    env = GridWorldCPPv4Env(
        size=args.size,
        obs_quantity=cfg["obs_quantity"],
        max_steps=cfg["max_steps"],
        render_mode="human",
    )
    model = PPO.load(
        model_path, device="cpu",
        custom_objects={"observation_space": env.observation_space},
    )

    obs, info = env.reset(seed=args.seed)
    terminated = truncated = False
    total_reward = 0.0
    while not (terminated or truncated):
        action, _ = model.predict(obs, deterministic=args.deterministic)
        obs, reward, terminated, truncated, info = env.step(int(action))
        total_reward += reward
    print(f"Run finished: total_reward={total_reward:.2f}, "
          f"coverage={info['coverage']:.1%}, terminated={terminated}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("train", help="Train a single stage")
    pt.add_argument("--size", type=int, default=5)
    pt.add_argument("--steps", type=int, default=500_000)
    pt.add_argument("--init", type=str, default=None)
    pt.add_argument("--n-envs", type=int, default=8)
    pt.add_argument("--ent-coef", type=float, default=None)
    pt.add_argument("--seed", type=int, default=0)
    pt.add_argument("--reset-value-head", action="store_true")
    pt.add_argument("--features-dim", type=int, default=128)
    pt.add_argument("--checkpoint-freq", type=int, default=1_000_000,
                    help="Salva checkpoint a cada N timesteps (0 desabilita)")
    pt.set_defaults(func=cmd_train)

    pc = sub.add_parser("curriculum",
                        help="Run the full 5x5 -> 10x10 -> 20x20 pipeline")
    pc.add_argument("--total-multiplier", type=float, default=1.0)
    pc.add_argument("--n-envs", type=int, default=8)
    pc.add_argument("--seed", type=int, default=0)
    pc.add_argument("--no-reset-value-head", action="store_true")
    pc.add_argument("--features-dim", type=int, default=128)
    pc.add_argument("--no-obstacle-random", action="store_true")
    pc.add_argument("--checkpoint-freq", type=int, default=1_000_000,
                    help="Salva checkpoint a cada N timesteps (0 desabilita)")
    pc.set_defaults(func=cmd_curriculum)

    pn = sub.add_parser("no-curriculum",
                        help="Train 20x20 from scratch (sanity check)")
    pn.add_argument("--total-multiplier", type=float, default=1.0)
    pn.add_argument("--n-envs", type=int, default=8)
    pn.add_argument("--seed", type=int, default=0)
    pn.add_argument("--features-dim", type=int, default=128)
    pn.add_argument("--checkpoint-freq", type=int, default=1_000_000,
                    help="Salva checkpoint a cada N timesteps (0 desabilita)")
    pn.set_defaults(func=cmd_no_curriculum)

    ptest = sub.add_parser("test", help="Evaluate a trained model")
    ptest.add_argument("--size", type=int, default=5)
    ptest.add_argument("--model", type=str, required=True)
    ptest.add_argument("--episodes", type=int, default=100)
    ptest.add_argument("--seed", type=int, default=10000)
    ptest.add_argument("--deterministic", action="store_true")
    ptest.set_defaults(func=cmd_test)

    prun = sub.add_parser("run", help="Render a single episode")
    prun.add_argument("--size", type=int, default=5)
    prun.add_argument("--model", type=str, required=True)
    prun.add_argument("--seed", type=int, default=0)
    prun.add_argument("--deterministic", action="store_true")
    prun.set_defaults(func=cmd_run)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
