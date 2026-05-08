import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class CPPFeatureExtractorV3(BaseFeaturesExtractor):
    """
    Extrator de features customizado para o ambiente CPP-v3.

    A entrada e um Dict com:
      - "global_map": (4, K, K) - mapa global egocentrico padded com K = 39
        para max_grid_size = 20 (K = 2*max_size - 1).
      - "agent": (4,) - posicao normalizada, cobertura, passos restantes
      - "frontier": (4,) - distancia normalizada para fronteira em cada direcao

    Diferencas para o extrator da v2:
      - O mapa de entrada e maior (~5x mais celulas que a janela 7x7), entao
        usamos convolucoes com stride para reduzir dimensao espacial.
      - Tres camadas convolucionais com strides 2/2/2 levam 39x39 -> ~5x5,
        capturando contexto global sem explosao de parametros.
    """

    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 256):
        super().__init__(observation_space, features_dim)

        global_shape = observation_space["global_map"].shape  # (C, K, K)
        agent_dim = int(observation_space["agent"].shape[0])
        frontier_dim = int(observation_space["frontier"].shape[0])

        n_channels = global_shape[0]
        k = global_shape[1]

        self.cnn = nn.Sequential(
            nn.Conv2d(n_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            sample = torch.zeros(1, n_channels, k, k)
            cnn_out_dim = self.cnn(sample).shape[1]

        self.cnn_proj = nn.Sequential(
            nn.Linear(cnn_out_dim, 256),
            nn.ReLU(),
        )

        self.scalar_proj = nn.Sequential(
            nn.Linear(agent_dim + frontier_dim, 32),
            nn.ReLU(),
        )

        self.combine = nn.Sequential(
            nn.Linear(256 + 32, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations):
        gm = observations["global_map"]
        agent = observations["agent"]
        frontier = observations["frontier"]

        cnn_features = self.cnn(gm)
        cnn_features = self.cnn_proj(cnn_features)

        scalars = torch.cat([agent, frontier], dim=1)
        scalar_features = self.scalar_proj(scalars)

        return self.combine(torch.cat([cnn_features, scalar_features], dim=1))
