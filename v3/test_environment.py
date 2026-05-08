#
# Testes do ambiente CPP-v3 (mapa global dinamico padded + FoV 5x5).
#
# Uso:
#   python test_environment.py
#   python -m unittest test_environment -v
#

import unittest
import numpy as np

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

from grid_world_cpp_v3 import (
    GridWorldCPPv3Env,
    UNKNOWN, FREE_UNVISITED, OBSTACLE, VISITED,
)
from cpp_feature_extractor_v3 import CPPFeatureExtractorV3

ENV_ID = "gymnasium_env/GridWorldCPP-v3-test"
MAX_GRID_SIZE = 20
EXPECTED_CANVAS = 2 * MAX_GRID_SIZE - 1  # 39


def make_env(size=5, obs_q=3, max_steps=200, sense_radius=2, max_grid_size=MAX_GRID_SIZE, seed=0):
    try:
        gym.register(id=ENV_ID, entry_point=GridWorldCPPv3Env)
    except Exception:
        pass
    env = gym.make(
        ENV_ID,
        size=size,
        obs_quantity=obs_q,
        max_steps=max_steps,
        max_grid_size=max_grid_size,
        sense_radius=sense_radius,
        render_mode="rgb_array",
    )
    env.reset(seed=seed)
    return env


class TestEnvironment(unittest.TestCase):

    def test_check_env_passes(self):
        env = make_env()
        check_env(env)

    def test_observation_shapes(self):
        env = make_env(size=10)
        obs, info = env.reset(seed=0)
        self.assertEqual(obs["agent"].shape, (4,))
        self.assertEqual(obs["global_map"].shape, (4, EXPECTED_CANVAS, EXPECTED_CANVAS))
        self.assertEqual(obs["frontier"].shape, (4,))

    def test_global_map_is_one_hot(self):
        env = make_env(size=10, seed=42)
        obs, _ = env.reset(seed=42)
        for _ in range(15):
            ch_sum = obs["global_map"].sum(axis=0)
            np.testing.assert_allclose(ch_sum, np.ones_like(ch_sum), atol=1e-6)
            obs, _, done, trunc, _ = env.step(env.action_space.sample())
            if done or trunc:
                break

    def test_global_map_egocentric_center(self):
        # A celula central do canvas deve sempre ter o agente (canal 0 = visitada).
        env = make_env(size=8, seed=1)
        obs, _ = env.reset(seed=1)
        center = MAX_GRID_SIZE - 1  # 19
        # canal 0 = visitada; canal 3 = unknown
        self.assertEqual(obs["global_map"][0, center, center], 1.0)

    def test_padding_outside_grid_is_blocked(self):
        # Em um grid 5x5 com canvas 39x39, com agente em (2,2), a maioria
        # do canvas e "fora do grid" e deve estar marcada no canal 1 (obstaculo/parede).
        # Buscamos um seed que ponha o agente perto do centro do grid.
        for seed in range(50):
            env = make_env(size=5, obs_q=0, seed=seed)
            obs, _ = env.reset(seed=seed)
            ax, ay = env.unwrapped._agent_location
            if 1 <= ax <= 3 and 1 <= ay <= 3:
                # canvas 39x39 = 1521 celulas; grid 5x5 = 25 celulas
                # entao no minimo 1521 - 25 = 1496 celulas devem estar em canal 1
                blocked_count = obs["global_map"][1].sum()
                self.assertGreaterEqual(blocked_count, 1490)
                return
        self.fail("Sem spawn central em 50 seeds")

    def test_5x5_field_of_view_senses_5x5(self):
        # Com sense_radius=2, ao resetar em um grid grande sem obstaculos,
        # exatamente 25 celulas (5x5) devem estar conhecidas. Procura spawn central.
        for seed in range(50):
            env = make_env(size=15, obs_q=0, sense_radius=2, seed=seed)
            obs, _ = env.reset(seed=seed)
            ax, ay = env.unwrapped._agent_location
            if 2 <= ax <= 12 and 2 <= ay <= 12:
                memory = env.unwrapped.memory
                known_count = (memory != UNKNOWN).sum()
                # 5x5 = 25 celulas
                self.assertEqual(known_count, 25)
                return
        self.fail("Sem spawn central em 50 seeds")

    def test_memory_grows_only(self):
        env = make_env(size=10, seed=1)
        unwrapped = env.unwrapped
        env.reset(seed=1)
        prev_unknown = (unwrapped.memory == UNKNOWN)
        for _ in range(50):
            _, _, done, trunc, _ = env.step(env.action_space.sample())
            curr_unknown = (unwrapped.memory == UNKNOWN)
            self.assertTrue(np.all(curr_unknown <= prev_unknown))
            prev_unknown = curr_unknown
            if done or trunc:
                break

    def test_full_coverage_terminates_episode(self):
        env = make_env(size=2, obs_q=0, max_steps=50, seed=0)
        env.reset(seed=0)
        terminated = False
        for _ in range(50):
            _, _, done, trunc, _ = env.step(env.action_space.sample())
            if done:
                terminated = True
                break
        self.assertTrue(terminated)

    def test_truncation_on_max_steps(self):
        env = make_env(size=20, obs_q=10, max_steps=5, seed=0)
        env.reset(seed=0)
        truncated = False
        for _ in range(5):
            _, _, done, trunc, _ = env.step(env.action_space.sample())
            if trunc:
                truncated = True
                break
        self.assertTrue(truncated)

    def test_obstacle_blocks_movement(self):
        env = make_env(size=4, obs_q=8, seed=7)
        env.reset(seed=7)
        unwrapped = env.unwrapped
        for _ in range(50):
            _, _, done, trunc, _ = env.step(env.action_space.sample())
            ax, ay = unwrapped._agent_location
            for ox, oy in unwrapped.obstacles_locations:
                self.assertFalse(ax == ox and ay == oy)
            if done or trunc:
                env.reset(seed=8)


class TestFeatureExtractor(unittest.TestCase):

    def test_forward_shape(self):
        env = make_env(size=10)
        extractor = CPPFeatureExtractorV3(env.observation_space, features_dim=128)
        obs, _ = env.reset(seed=0)
        batch = {
            "agent": torch.tensor(obs["agent"]).unsqueeze(0),
            "global_map": torch.tensor(obs["global_map"]).unsqueeze(0),
            "frontier": torch.tensor(obs["frontier"]).unsqueeze(0),
        }
        out = extractor(batch)
        self.assertEqual(out.shape, (1, 128))

    def test_works_in_ppo_pipeline(self):
        def _t():
            return make_env(size=5)
        venv = DummyVecEnv([_t])
        policy_kwargs = dict(
            features_extractor_class=CPPFeatureExtractorV3,
            features_extractor_kwargs=dict(features_dim=64),
            net_arch=dict(pi=[32, 32], vf=[32, 32]),
        )
        model = PPO(
            "MultiInputPolicy", venv,
            policy_kwargs=policy_kwargs,
            n_steps=32, batch_size=16, n_epochs=1,
            verbose=0, device="cpu",
        )
        model.learn(total_timesteps=64)


class TestTransferLearning(unittest.TestCase):

    def test_load_across_grid_sizes(self):
        # canvas tem o mesmo tamanho fixo (39x39) para qualquer grid <= MAX_SIZE,
        # entao transfer 5 -> 10 -> 20 funciona sem mudanca de shape.
        def _t5():
            return make_env(size=5, obs_q=3)
        v5 = DummyVecEnv([_t5])
        policy_kwargs = dict(
            features_extractor_class=CPPFeatureExtractorV3,
            features_extractor_kwargs=dict(features_dim=64),
            net_arch=dict(pi=[32, 32], vf=[32, 32]),
        )
        m = PPO("MultiInputPolicy", v5, policy_kwargs=policy_kwargs,
                n_steps=32, batch_size=16, n_epochs=1, verbose=0, device="cpu")
        m.learn(total_timesteps=64)

        import tempfile, os
        tmp_path = os.path.join(tempfile.gettempdir(), "tmp_v3_test_model")
        m.save(tmp_path)

        def _t10():
            return make_env(size=10, obs_q=12, max_steps=400)
        v10 = DummyVecEnv([_t10])
        m2 = PPO.load(tmp_path, env=v10, device="cpu")
        m2.learn(total_timesteps=64)

        def _t20():
            return make_env(size=20, obs_q=48, max_steps=800)
        v20 = DummyVecEnv([_t20])
        m3 = PPO.load(tmp_path, env=v20, device="cpu")
        m3.learn(total_timesteps=64)

        os.remove(tmp_path + ".zip")


if __name__ == "__main__":
    unittest.main(verbosity=2)
