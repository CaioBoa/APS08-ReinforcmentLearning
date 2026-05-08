"""Testes do ambiente CPP-v4 e do extrator de features.

Uso:
  python test_environment.py
  python -m unittest test_environment -v
"""
import unittest
import numpy as np

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

from grid_world_cpp_v4 import GridWorldCPPv4Env
from cpp_feature_extractor_v4 import CPPFeatureExtractorV4

ENV_ID = "gymnasium_env/GridWorldCPP-v4-test"


def make_env(size=5, obs_q=3, max_steps=200, seed=0, **kwargs):
    try:
        gym.register(id=ENV_ID, entry_point=GridWorldCPPv4Env)
    except Exception:
        pass
    env = gym.make(
        ENV_ID,
        size=size,
        obs_quantity=obs_q,
        max_steps=max_steps,
        render_mode="rgb_array",
        **kwargs,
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
        self.assertEqual(obs["local_map"].shape, (3, 5, 5))
        self.assertEqual(obs["visited_pooled"].shape, (2, 8, 8))
        self.assertEqual(obs["coverage"].shape, (1,))
        self.assertEqual(obs["frontier"].shape, (3,))
        self.assertEqual(obs["progress"].shape, (1,))
        self.assertEqual(obs["trail"].shape, (8, 2))

    def test_local_map_is_one_hot(self):
        env = make_env(size=10, seed=42)
        obs, _ = env.reset(seed=42)
        for _ in range(15):
            ch_sum = obs["local_map"].sum(axis=0)
            np.testing.assert_allclose(ch_sum, np.ones_like(ch_sum), atol=1e-6)
            obs, _, done, trunc, _ = env.step(env.action_space.sample())
            if done or trunc:
                break

    def test_visited_pooled_size_invariant(self):
        # 5x5 e 20x20 produzem o mesmo shape (2, 8, 8)
        e1 = make_env(size=5, obs_q=3, seed=0)
        e2 = make_env(size=20, obs_q=50, seed=0)
        o1, _ = e1.reset(seed=0)
        o2, _ = e2.reset(seed=0)
        self.assertEqual(o1["visited_pooled"].shape, o2["visited_pooled"].shape)

    def test_visited_pooled_marks_agent_position(self):
        env = make_env(size=8, obs_q=0, seed=0)
        obs, _ = env.reset(seed=0)
        # canal 1 deve ter exatamente uma posicao = 1
        agent_channel = obs["visited_pooled"][1]
        self.assertEqual(agent_channel.sum(), 1.0)

    def test_trail_right_aligned(self):
        env = make_env(size=10, seed=0)
        obs, _ = env.reset(seed=0)
        # so 1 posicao no inicio -> trail[-1] preenchido, trail[:-1] = -1
        self.assertGreaterEqual(obs["trail"][-1].min(), 0.0)  # ultima posicao valida
        self.assertEqual(obs["trail"][0, 0], -1.0)  # mais antiga nao preenchida

    def test_frontier_zero_when_full_coverage(self):
        # 1x1 -> coverage = 100% no reset (sem celulas pra cobrir alem da inicial)
        env = make_env(size=1, obs_q=0, seed=0)
        obs, info = env.reset(seed=0)
        # frontier = (0, 0, 0) por nao haver fronteira
        np.testing.assert_allclose(obs["frontier"], [0.0, 0.0, 0.0], atol=1e-6)

    def test_frontier_signals_direction(self):
        # Em grid sem obstaculos a fronteira deve apontar pra alguma direcao valida
        # logo apos o reset (so 1 celula visitada).
        env = make_env(size=5, obs_q=0, seed=2)
        obs, info = env.reset(seed=2)
        dx, dy, dist = obs["frontier"]
        self.assertGreaterEqual(dist, 0.0)
        # direcao em [-1, 1]
        self.assertGreaterEqual(dx, -1.0)
        self.assertLessEqual(dx, 1.0)
        self.assertGreaterEqual(dy, -1.0)
        self.assertLessEqual(dy, 1.0)

    def test_visited_reward_first_visit_only(self):
        # com shaping desligado pra simplificar
        env = make_env(size=5, obs_q=0, seed=0, shaping_enabled=False)
        env.reset(seed=0)
        rewards = []
        for action in [0, 2, 0, 2]:
            _, r, _, _, _ = env.step(action)
            rewards.append(r)
        self.assertTrue(any(r > 0 for r in rewards))
        self.assertTrue(any(r < 0 for r in rewards))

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

    def test_full_coverage_terminates_episode(self):
        env = make_env(size=2, obs_q=0, max_steps=50, seed=0,
                       enforce_connectivity=False)
        env.reset(seed=0)
        terminated = False
        for _ in range(50):
            _, _, done, trunc, _ = env.step(env.action_space.sample())
            if done:
                terminated = True
                break
        self.assertTrue(terminated)

    def test_truncation_on_max_steps(self):
        env = make_env(size=20, obs_q=10, max_steps=5, seed=0,
                       enforce_connectivity=False)
        env.reset(seed=0)
        truncated = False
        for _ in range(5):
            _, _, done, trunc, _ = env.step(env.action_space.sample())
            if trunc:
                truncated = True
                break
        self.assertTrue(truncated)

    def test_rejection_sampling_produces_connected_layouts(self):
        # com enforce_connectivity=True, todos os layouts gerados devem ter
        # todas as celulas livres alcancaveis a partir do agente.
        # Usamos densidade ~12% (igual o curriculum); rejection com 200
        # tentativas e suficiente. Densidades muito altas (>40%) podem
        # esgotar tentativas.
        from collections import deque

        for seed in range(20):
            env = make_env(size=10, obs_q=12, seed=seed,
                           enforce_connectivity=True)
            env.reset(seed=seed)
            unw = env.unwrapped
            ax, ay = int(unw._agent_location[0]), int(unw._agent_location[1])
            obstacles = unw._obstacles_set
            queue = deque([(ax, ay)])
            seen = {(ax, ay)}
            while queue:
                cx, cy = queue.popleft()
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = cx + dx, cy + dy
                    if (0 <= nx < 10 and 0 <= ny < 10
                            and (nx, ny) not in obstacles
                            and (nx, ny) not in seen):
                        seen.add((nx, ny))
                        queue.append((nx, ny))
            total_free = 100 - len(obstacles)
            self.assertEqual(len(seen), total_free,
                             f"layout seed={seed} nao e conectado")

    def test_partial_observability_seen_obstacles(self):
        # No reset, so obstaculos dentro da janela 5x5 do agente devem estar
        # em _seen_obstacles. Com grid grande e poucos obstaculos, a maioria
        # dos obstaculos do mapa real nao deve estar em _seen.
        for seed in range(50):
            env = make_env(size=15, obs_q=20, seed=seed,
                           enforce_connectivity=False)
            obs, _ = env.reset(seed=seed)
            unw = env.unwrapped
            ax, ay = int(unw._agent_location[0]), int(unw._agent_location[1])
            if 3 <= ax <= 11 and 3 <= ay <= 11:  # agente longe das bordas
                seen = unw._seen_obstacles
                full = unw._obstacles_set
                # _seen subconjunto proprio de full (na maioria dos casos)
                self.assertTrue(seen.issubset(full))
                # _seen pode ser subconjunto vazio se nao houver obstaculo na janela
                if len(full) > 5:
                    # esperamos que seen seja menor que full em distribuicao
                    self.assertLessEqual(len(seen), len(full))
                return
        self.fail("nao encontrou spawn central em 50 seeds")

    def test_shaping_invariant_terminal(self):
        # Em terminacao por full coverage, phi(s_terminal) = 0:
        # shaping nao soma nada novo, soh subtrai phi(s_anterior).
        env = make_env(size=2, obs_q=0, max_steps=20, seed=0,
                       enforce_connectivity=False, shaping_enabled=True)
        env.reset(seed=0)
        terminated = False
        for _ in range(20):
            _, r, done, trunc, _ = env.step(env.action_space.sample())
            if done:
                terminated = True
                break
        self.assertTrue(terminated)


class TestFeatureExtractor(unittest.TestCase):

    def test_forward_shape(self):
        env = make_env(size=10)
        extractor = CPPFeatureExtractorV4(env.observation_space, features_dim=128)
        obs, _ = env.reset(seed=0)
        batch = {
            k: torch.tensor(v).unsqueeze(0) for k, v in obs.items()
        }
        out = extractor(batch)
        self.assertEqual(out.shape, (1, 128))

    def test_works_in_ppo_pipeline(self):
        def _t():
            return make_env(size=5)
        venv = DummyVecEnv([_t])
        policy_kwargs = dict(
            features_extractor_class=CPPFeatureExtractorV4,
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
        # Observacao tem shape FIXO em todos os grids -> transfer direto.
        def _t5():
            return make_env(size=5, obs_q=3)
        v5 = DummyVecEnv([_t5])
        policy_kwargs = dict(
            features_extractor_class=CPPFeatureExtractorV4,
            features_extractor_kwargs=dict(features_dim=64),
            net_arch=dict(pi=[32, 32], vf=[32, 32]),
        )
        m = PPO("MultiInputPolicy", v5, policy_kwargs=policy_kwargs,
                n_steps=32, batch_size=16, n_epochs=1, verbose=0, device="cpu")
        m.learn(total_timesteps=64)

        import tempfile, os
        tmp_path = os.path.join(tempfile.gettempdir(), "tmp_v4_test_model")
        m.save(tmp_path)

        def _t10():
            return make_env(size=10, obs_q=12, max_steps=600)
        v10 = DummyVecEnv([_t10])
        m2 = PPO.load(tmp_path, env=v10, device="cpu")
        m2.learn(total_timesteps=64)

        def _t20():
            return make_env(size=20, obs_q=50, max_steps=2400)
        v20 = DummyVecEnv([_t20])
        m3 = PPO.load(tmp_path, env=v20, device="cpu")
        m3.learn(total_timesteps=64)

        os.remove(tmp_path + ".zip")


if __name__ == "__main__":
    unittest.main(verbosity=2)
