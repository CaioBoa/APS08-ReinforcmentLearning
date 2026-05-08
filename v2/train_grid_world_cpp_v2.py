#
# Treinamento do agente CPP v2 com:
#   - Ambiente GridWorldCPP-v2 (mapa de memoria + janela egocentrica + fronteira)
#   - PPO com extrator de features CNN customizado
#   - Curriculum learning: 5x5 -> 10x10 -> 20x20 (transfer learning entre fases)
#
# Modos:
#   python train_grid_world_cpp_v2.py train --phase 5            # treina do zero em 5x5
#   python train_grid_world_cpp_v2.py train --phase 10 --from <model.zip>  # transfer 5x5 -> 10x10
#   python train_grid_world_cpp_v2.py train --phase 20 --from <model.zip>  # transfer 10x10 -> 20x20
#   python train_grid_world_cpp_v2.py train --phase all          # treina as 3 fases em sequencia
#   python train_grid_world_cpp_v2.py test  --phase 10 --model <model.zip>
#   python train_grid_world_cpp_v2.py run   --phase 10 --model <model.zip>
#

import argparse
import os
import sys
from datetime import datetime

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv

from grid_world_cpp_v2 import GridWorldCPPv2Env
from cpp_feature_extractor import CPPFeatureExtractor


ENV_ID = "gymnasium_env/GridWorldCPP-v2"

# Configuracao por fase (size, obstaculos, max_steps, timesteps, n_envs, ent_coef, lr)
PHASE_CONFIG = {
    5:  dict(size=5,  obs_quantity=3,  max_steps=200,  timesteps=600_000,  n_envs=8, ent_coef=0.02, lr=3e-4),
    10: dict(size=10, obs_quantity=12, max_steps=400,  timesteps=1_500_000, n_envs=8, ent_coef=0.01, lr=2e-4),
    20: dict(size=20, obs_quantity=48, max_steps=800,  timesteps=3_000_000, n_envs=8, ent_coef=0.005, lr=1e-4),
}

LOCAL_VIEW = 7
SENSE_RADIUS = 1


def register_env():
    try:
        gym.register(id=ENV_ID, entry_point=GridWorldCPPv2Env)
    except Exception:
        pass


def make_env(size, obs_quantity, max_steps, render_mode=None, seed: int = 0):
    def _thunk():
        env = gym.make(
            ENV_ID,
            size=size,
            obs_quantity=obs_quantity,
            max_steps=max_steps,
            local_view=LOCAL_VIEW,
            sense_radius=SENSE_RADIUS,
            render_mode=render_mode,
        )
        env.reset(seed=seed)
        return env
    return _thunk


def build_vec_env(size, obs_quantity, max_steps, n_envs):
    fns = [make_env(size, obs_quantity, max_steps, seed=i) for i in range(n_envs)]
    if n_envs == 1 or os.name == "nt":
        # No Windows o SubprocVecEnv tem custo alto e as vezes problemas com pygame.
        # DummyVecEnv e mais simples e estavel.
        return DummyVecEnv(fns)
    return SubprocVecEnv(fns)


def policy_kwargs():
    return dict(
        features_extractor_class=CPPFeatureExtractor,
        features_extractor_kwargs=dict(features_dim=256),
        net_arch=dict(pi=[128, 128], vf=[128, 128]),
    )


def train_phase(phase: int, from_model: str | None, run_tag: str | None = None):
    cfg = PHASE_CONFIG[phase]
    register_env()

    env = build_vec_env(cfg["size"], cfg["obs_quantity"], cfg["max_steps"], cfg["n_envs"])

    if from_model:
        print(f"--- Loading model from {from_model} for transfer to phase {phase} ---")
        model = PPO.load(
            from_model,
            env=env,
            device="cpu",
            custom_objects={
                "learning_rate": cfg["lr"],
                "ent_coef": cfg["ent_coef"],
            },
        )
        # Re-aplica parametros pos-load (alguns sao salvos no zip)
        model.learning_rate = cfg["lr"]
        model.ent_coef = cfg["ent_coef"]
    else:
        model = PPO(
            "MultiInputPolicy",
            env,
            verbose=1,
            ent_coef=cfg["ent_coef"],
            learning_rate=cfg["lr"],
            n_steps=2048,
            batch_size=256,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            policy_kwargs=policy_kwargs(),
            device="cpu",
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = run_tag or timestamp
    log_dir = f"log/ppo_cpp_v2_phase{phase}_{tag}"
    model_path = f"data/ppo_cpp_v2_phase{phase}_{tag}.zip"
    os.makedirs("data", exist_ok=True)
    os.makedirs("log", exist_ok=True)

    new_logger = configure(log_dir, ["stdout", "csv", "tensorboard"])
    model.set_logger(new_logger)

    print(
        f"--- Training phase {phase} (size={cfg['size']}, obs={cfg['obs_quantity']}, "
        f"max_steps={cfg['max_steps']}, timesteps={cfg['timesteps']}, n_envs={cfg['n_envs']}) ---"
    )
    reset_num_timesteps = from_model is None
    model.learn(total_timesteps=cfg["timesteps"], reset_num_timesteps=reset_num_timesteps)
    model.save(model_path)
    print(f"--- Phase {phase} done. Model saved to {model_path}. Logs in {log_dir} ---")
    return model_path


def train_all(initial_from: str | None = None):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    last_model = initial_from
    for phase in (5, 10, 20):
        last_model = train_phase(phase, last_model, run_tag=f"curriculum_{timestamp}")
    print(f"\nAll phases trained. Final model: {last_model}")


def evaluate(phase: int, model_path: str, num_episodes: int = 100, deterministic: bool = False):
    cfg = PHASE_CONFIG[phase]
    register_env()
    env = gym.make(
        ENV_ID,
        size=cfg["size"],
        obs_quantity=cfg["obs_quantity"],
        max_steps=cfg["max_steps"],
        local_view=LOCAL_VIEW,
        sense_radius=SENSE_RADIUS,
        render_mode="rgb_array",
    )

    model = PPO.load(model_path, device="cpu")
    print(f"--- Evaluating phase {phase} ({cfg['size']}x{cfg['size']}) with {num_episodes} episodes ---")

    full_coverage_count = 0
    coverages = []
    steps_list = []
    for i in range(num_episodes):
        obs, info = env.reset()
        done = False
        truncated = False
        steps = 0
        while not (done or truncated):
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, reward, done, truncated, info = env.step(action.item())
            steps += 1
        coverages.append(info["coverage"])
        steps_list.append(steps)
        if done and not truncated:
            full_coverage_count += 1
            print(f"Episode {i+1}: Full coverage in {steps} steps.")
        else:
            print(f"Episode {i+1}: Coverage {info['coverage']:.1%} in {steps} steps.")

    rate = full_coverage_count / num_episodes * 100
    avg_cov = float(np.mean(coverages)) * 100
    std_cov = float(np.std(coverages)) * 100
    avg_steps = float(np.mean(steps_list))
    print("\n--- Test Finished ---")
    print(f"Full Coverage Rate: {rate:.2f}% ({full_coverage_count}/{num_episodes})")
    print(f"Average Coverage: {avg_cov:.2f}% (std {std_cov:.2f}) min {min(coverages)*100:.1f} max {max(coverages)*100:.1f}")
    print(f"Average Steps: {avg_steps:.1f} (min {min(steps_list)} max {max(steps_list)})")
    return rate, avg_cov


def run_episode(phase: int, model_path: str):
    cfg = PHASE_CONFIG[phase]
    register_env()
    env = gym.make(
        ENV_ID,
        size=cfg["size"],
        obs_quantity=cfg["obs_quantity"],
        max_steps=cfg["max_steps"],
        local_view=LOCAL_VIEW,
        sense_radius=SENSE_RADIUS,
        render_mode="human",
    )

    model = PPO.load(model_path, device="cpu")

    action_name = {0: "right", 1: "up", 2: "left", 3: "down"}

    obs, info = env.reset()
    done = False
    truncated = False
    steps = 0
    total = 0.0
    while not (done or truncated):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, info = env.step(action.item())
        total += float(reward)
        steps += 1
        print(
            f"Step {steps:3d} | Action: {action_name[action.item()]:5s} | "
            f"Reward: {reward:+6.2f} | Coverage: {info['coverage']:.1%}"
        )
    print(f"\n--- Run finished --- Steps: {steps} Total reward: {total:.2f} Coverage: {info['coverage']:.1%}")


def main():
    parser = argparse.ArgumentParser(description="Train/test CPP v2 (curriculum + CNN extractor)")
    parser.add_argument("mode", choices=["train", "test", "run"])
    parser.add_argument("--phase", type=str, default="5",
                        help="5, 10, 20 ou 'all' (curriculum completo). Default: 5")
    parser.add_argument("--from", dest="from_model", type=str, default=None,
                        help="Caminho de um modelo .zip para transfer learning")
    parser.add_argument("--model", type=str, default=None,
                        help="Caminho do modelo .zip para test/run")
    parser.add_argument("--episodes", type=int, default=100,
                        help="Numero de episodios em test")
    parser.add_argument("--deterministic", action="store_true",
                        help="Usa politica deterministica em test/run")
    args = parser.parse_args()

    if args.mode == "train":
        if args.phase == "all":
            train_all(initial_from=args.from_model)
        else:
            phase = int(args.phase)
            if phase not in PHASE_CONFIG:
                print(f"Phase invalida: {phase}. Use 5, 10, 20 ou all.")
                sys.exit(1)
            train_phase(phase, args.from_model)
    else:
        if args.model is None:
            print("--model e obrigatorio para test/run")
            sys.exit(1)
        phase = int(args.phase)
        if phase not in PHASE_CONFIG:
            print(f"Phase invalida: {phase}.")
            sys.exit(1)
        if args.mode == "test":
            evaluate(phase, args.model, num_episodes=args.episodes, deterministic=args.deterministic)
        else:
            run_episode(phase, args.model)


if __name__ == "__main__":
    main()
