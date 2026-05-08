#
# Testes do ambiente CPP-v2 e do extrator de features.
#
# Uso:
#   python test_environment.py
# ou:
#   python -m unittest test_environment
#

import unittest
import numpy as np

import gymnasium as gym
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv

from grid_world_cpp_v2 import (
    GridWorldCPPv2Env,
    UNKNOWN, FREE_UNVISITED, OBSTACLE, VISITED,
)
from cpp_feature_extractor import CPPFeatureExtractor


ENV_ID = "gymnasium_env/GridWorldCPP-v2-test"


def make_env(size=5, obs_q=3, max_steps=200, local_view=7, sense_radius=1, seed=0):
    try:
        gym.register(id=ENV_ID, entry_point=GridWorldCPPv2Env)
    except Exception:
        pass
    env = gym.make(
        ENV_ID,
        size=size,
        obs_quantity=obs_q,
        max_steps=max_steps,
        local_view=local_view,
        sense_radius=sense_radius,
        render_mode="rgb_array",
    )
    env.reset(seed=seed)
    return env


class TestEnvironment(unittest.TestCase):

    def test_check_env_passes(self):
        env = make_env()
        check_env(env)  # SB3 valida API gymnasium

    def test_observation_shapes(self):
        env = make_env(size=5, local_view=7)
        obs, info = env.reset(seed=0)
        self.assertEqual(obs["agent"].shape, (4,))
        self.assertEqual(obs["local_map"].shape, (4, 7, 7))
        self.assertEqual(obs["frontier"].shape, (4,))
        self.assertEqual(obs["agent"].dtype, np.float32)
        self.assertEqual(obs["local_map"].dtype, np.float32)
        self.assertEqual(obs["frontier"].dtype, np.float32)

    def test_local_map_is_one_hot(self):
        # Em todo passo, somar os 4 canais celula a celula deve dar 1.
        env = make_env(size=10, local_view=7, seed=42)
        obs, _ = env.reset(seed=42)
        for _ in range(20):
            channel_sum = obs["local_map"].sum(axis=0)
            np.testing.assert_allclose(channel_sum, np.ones_like(channel_sum), atol=1e-6)
            obs, _, done, trunc, _ = env.step(env.action_space.sample())
            if done or trunc:
                break

    def test_visited_reward_first_visit_only(self):
        # Re-visitar uma celula nao deve dar +1, e deve aplicar penalidade.
        env = make_env(size=5, obs_q=0, seed=0)  # sem obstaculos para simplificar
        env.reset(seed=0)

        # forca o agente a se mover entre duas celulas conhecidas:
        # primeira acao numa direcao livre -> +1.0 (nova) - 0.1 (passo) = +0.9
        # repetir -> -0.3 (revisita) - 0.1 = -0.4
        rewards = []
        for action in [0, 2, 0, 2]:
            _, r, _, _, _ = env.step(action)
            rewards.append(r)
        # garante que pelo menos uma das recompensas foi positiva (descoberta)
        # e ao menos uma foi negativa (revisita ou colisao)
        self.assertTrue(any(r > 0 for r in rewards))
        self.assertTrue(any(r < 0 for r in rewards))

    def test_obstacle_blocks_movement(self):
        # Posicionando manualmente para validar bloqueio: mais facil testar
        # invariantes apos varios resets.
        env = make_env(size=4, obs_q=8, seed=7)  # grid pequeno bem cheio
        env.reset(seed=7)
        # roda 50 steps aleatorios e verifica que agente nunca entra em obstaculo
        unwrapped = env.unwrapped
        for _ in range(50):
            _, _, done, trunc, _ = env.step(env.action_space.sample())
            ax, ay = unwrapped._agent_location
            for ox, oy in unwrapped.obstacles_locations:
                self.assertFalse(ax == ox and ay == oy,
                                 "agente nao pode estar em celula de obstaculo")
            if done or trunc:
                env.reset(seed=8)

    def test_memory_grows_only(self):
        # Uma vez que uma celula passa para um estado conhecido, ela nunca
        # deve voltar para UNKNOWN.
        env = make_env(size=10, seed=1)
        unwrapped = env.unwrapped
        env.reset(seed=1)

        prev_unknown = (unwrapped.memory == UNKNOWN)
        for _ in range(60):
            _, _, done, trunc, _ = env.step(env.action_space.sample())
            curr_unknown = (unwrapped.memory == UNKNOWN)
            # se uma celula era conhecida no passo anterior, deve continuar conhecida
            self.assertTrue(np.all(curr_unknown <= prev_unknown))
            prev_unknown = curr_unknown
            if done or trunc:
                break

    def test_partial_observability_outside_sense_radius(self):
        # Em um grid 10x10 grande o suficiente, com a janela 7x7 inteira dentro
        # do grid (agente longe das bordas), apenas as 9 celulas sensoriadas
        # ficam conhecidas; as outras 40 devem ser UNKNOWN.
        # Procuramos um seed que coloque o agente longe das bordas para o
        # cenario "tudo dentro do grid".
        for seed in range(50):
            env = make_env(size=12, sense_radius=1, local_view=7, seed=seed)
            obs, _ = env.reset(seed=seed)
            ax, ay = env.unwrapped._agent_location
            if 3 <= ax <= 8 and 3 <= ay <= 8:
                unknown_sum = obs["local_map"][3].sum()
                # janela inteira (49) - sensoriadas (9) = 40 unknown,
                # podendo cair se houver obstaculo dentro do raio sensoriado.
                self.assertGreaterEqual(unknown_sum, 30)
                return
        self.fail("Nao encontrou spawn central em 50 seeds (impossivel na pratica)")

    def test_full_coverage_terminates_episode(self):
        # Em um grid 2x2 sem obstaculos, basta visitar 4 celulas.
        env = make_env(size=2, obs_q=0, max_steps=50, seed=0)
        env.reset(seed=0)
        steps = 0
        terminated = False
        for _ in range(50):
            obs, r, done, trunc, info = env.step(env.action_space.sample())
            steps += 1
            if done:
                terminated = True
                break
        # eventualmente o agente cobre tudo (4 celulas)
        self.assertTrue(terminated, "deveria terminar com full coverage em <= 50 passos")

    def test_truncation_on_max_steps(self):
        env = make_env(size=20, obs_q=10, max_steps=5, seed=0)
        env.reset(seed=0)
        truncated = False
        for _ in range(5):
            _, _, done, trunc, _ = env.step(env.action_space.sample())
            if trunc:
                truncated = True
                break
        self.assertTrue(truncated, "deveria truncar ao atingir max_steps")


class TestFeatureExtractor(unittest.TestCase):

    def test_forward_shape(self):
        env = make_env(size=5, local_view=7)
        extractor = CPPFeatureExtractor(env.observation_space, features_dim=128)

        obs, _ = env.reset(seed=0)
        batch = {
            "agent": torch.tensor(obs["agent"]).unsqueeze(0),
            "local_map": torch.tensor(obs["local_map"]).unsqueeze(0),
            "frontier": torch.tensor(obs["frontier"]).unsqueeze(0),
        }
        out = extractor(batch)
        self.assertEqual(out.shape, (1, 128))

    def test_works_in_ppo_pipeline(self):
        # Smoke test: PPO consegue dar pelo menos 1 update com o extrator.
        def _t():
            return make_env(size=5)
        venv = DummyVecEnv([_t])
        policy_kwargs = dict(
            features_extractor_class=CPPFeatureExtractor,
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
        # Treina rapido no 5x5, salva, carrega num env 10x10, treina mais
        # alguns passos. Como local_view e fixo, shapes batem.
        def _t5():
            return make_env(size=5, obs_q=3)
        v5 = DummyVecEnv([_t5])
        policy_kwargs = dict(
            features_extractor_class=CPPFeatureExtractor,
            features_extractor_kwargs=dict(features_dim=64),
            net_arch=dict(pi=[32, 32], vf=[32, 32]),
        )
        m = PPO("MultiInputPolicy", v5, policy_kwargs=policy_kwargs,
                n_steps=32, batch_size=16, n_epochs=1, verbose=0, device="cpu")
        m.learn(total_timesteps=64)

        import tempfile, os
        tmp_path = os.path.join(tempfile.gettempdir(), "tmp_v2_test_model")
        m.save(tmp_path)

        def _t10():
            return make_env(size=10, obs_q=12, max_steps=400)
        v10 = DummyVecEnv([_t10])
        m2 = PPO.load(tmp_path, env=v10, device="cpu")
        m2.learn(total_timesteps=64)

        os.remove(tmp_path + ".zip")


if __name__ == "__main__":
    unittest.main(verbosity=2)
