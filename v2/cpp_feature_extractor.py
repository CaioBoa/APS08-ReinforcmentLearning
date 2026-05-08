import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class CPPFeatureExtractor(BaseFeaturesExtractor):
    """
    Extrator de features customizado para o ambiente CPP-v2.

    A entrada e um Dict com:
      - "local_map": (4, K, K) - janela egocentrica multi-canal
      - "agent": (4,) - posicao normalizada, cobertura, passos restantes
      - "frontier": (4,) - distancia normalizada para fronteira em cada direcao

    O extrator usa uma pequena CNN para a janela espacial e concatena com as
    features escalares do agente e da fronteira.

    A escolha de uma CNN se justifica porque o local_map e essencialmente
    uma "imagem" de canais binarios; conv2d explora a invariancia de
    translacao espacial e generaliza muito melhor para grids maiores do que
    um MLP, que precisaria reaprender posicoes absolutas.
    """

    def __init__(self, observation_space: gym.spaces.Dict, features_dim: int = 256):
        super().__init__(observation_space, features_dim)

        local_shape = observation_space["local_map"].shape  # (C, K, K)
        agent_dim = int(observation_space["agent"].shape[0])
        frontier_dim = int(observation_space["frontier"].shape[0])

        n_channels = local_shape[0]
        k = local_shape[1]

        # CNN compacta - conv-relu x2, padding mantem dimensao espacial
        self.cnn = nn.Sequential(
            nn.Conv2d(n_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            sample = torch.zeros(1, n_channels, k, k)
            cnn_out_dim = self.cnn(sample).shape[1]

        self.cnn_proj = nn.Sequential(
            nn.Linear(cnn_out_dim, 128),
            nn.ReLU(),
        )

        self.scalar_proj = nn.Sequential(
            nn.Linear(agent_dim + frontier_dim, 32),
            nn.ReLU(),
        )

        self.combine = nn.Sequential(
            nn.Linear(128 + 32, features_dim),
            nn.ReLU(),
        )

    def forward(self, observations):
        local = observations["local_map"]
        agent = observations["agent"]
        frontier = observations["frontier"]

        cnn_features = self.cnn(local)
        cnn_features = self.cnn_proj(cnn_features)

        scalars = torch.cat([agent, frontier], dim=1)
        scalar_features = self.scalar_proj(scalars)

        return self.combine(torch.cat([cnn_features, scalar_features], dim=1))
