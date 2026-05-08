from typing import Optional
import numpy as np
import gymnasium as gym

import pygame

#
# Coverage Path Planning v2 (CPP-v2): aprimoramento do GridWorldCPPEnv
# voltado para generalizar para grids maiores (5x5 -> 10x10 -> 20x20).
#
# Diferencas em relacao a v1:
#   - O agente mantem um "mapa de memoria" persistente do que ja observou.
#     A cada passo o agente percebe um circulo de raio SENSE_RADIUS em torno
#     da sua posicao (mantendo a observabilidade parcial). Cells fora desse
#     raio so podem ser conhecidas se o agente ja passou perto delas.
#   - A observacao expoe uma janela egocentrica de tamanho fixo (LOCAL_VIEW)
#     extraida desse mapa de memoria. Como o tamanho da janela nao depende
#     do tamanho do grid, o mesmo modelo se aplica a 5x5, 10x10 e 20x20.
#   - Cada celula da janela e codificada em 4 canais one-hot:
#       canal 0 = visitada (ja foi pisada pelo agente)
#       canal 1 = obstaculo conhecido / parede (inclui out-of-bounds)
#       canal 2 = livre conhecida e nao visitada
#       canal 3 = desconhecida (ainda nao percebida)
#   - Inclui tambem 4 features de fronteira (sentido cardeal mais proximo de
#     uma celula livre nao visitada conhecida) para guiar a exploracao em
#     longa distancia, calculadas APENAS sobre o mapa de memoria, ou seja,
#     respeitando observabilidade parcial.
#   - Inclui passos restantes normalizados, para o agente aprender a planejar
#     em horizontes diferentes.
#

UNKNOWN = 0
FREE_UNVISITED = 1
OBSTACLE = 2
VISITED = 3


class GridWorldCPPv2Env(gym.Env):

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        render_mode=None,
        size: int = 5,
        obs_quantity: int = 3,
        max_steps: int = 200,
        local_view: int = 7,
        sense_radius: int = 1,
    ):
        self.size = size
        self.window_size = 512
        self.obs_quantity = obs_quantity
        self.obstacles_locations = []
        self.count_steps = 0
        self.max_steps = max_steps

        # tamanho da janela egocentrica (impar), e raio de percepcao a cada step
        assert local_view % 2 == 1, "local_view must be odd"
        self.local_view = local_view
        self.local_half = local_view // 2
        self.sense_radius = sense_radius

        self.visited = set()
        # mapa de memoria do agente: matriz size x size com codigos UNKNOWN/...
        self.memory = np.full((self.size, self.size), UNKNOWN, dtype=np.int8)

        self._agent_location = np.array([-1, -1], dtype=int)

        # Observacao composta:
        #   agent: x_norm, y_norm, coverage, steps_remaining_norm (4,)
        #   local_map: (4, K, K) one-hot (visited / obstacle / free-known / unknown)
        #   frontier: 4 features cardinais com distancia normalizada a fronteira
        self.observation_space = gym.spaces.Dict({
            "agent": gym.spaces.Box(
                low=np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            ),
            "local_map": gym.spaces.Box(
                low=0.0,
                high=1.0,
                shape=(4, self.local_view, self.local_view),
                dtype=np.float32,
            ),
            "frontier": gym.spaces.Box(
                low=0.0,
                high=1.0,
                shape=(4,),
                dtype=np.float32,
            ),
        })

        self.action_space = gym.spaces.Discrete(4)
        self._action_to_direction = {
            0: np.array([1, 0]),   # right
            1: np.array([0, -1]),  # up
            2: np.array([-1, 0]),  # left
            3: np.array([0, 1]),   # down
        }

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        self.window = None
        self.clock = None

    @property
    def total_free_cells(self):
        return self.size * self.size - len(self.obstacles_locations)

    @property
    def coverage_ratio(self):
        return len(self.visited) / self.total_free_cells if self.total_free_cells > 0 else 1.0

    def _is_obstacle_cell(self, x, y):
        for loc in self.obstacles_locations:
            if loc[0] == x and loc[1] == y:
                return True
        return False

    def _sense(self):
        # Atualiza mapa de memoria com base no que esta dentro do raio de percepcao
        ax, ay = int(self._agent_location[0]), int(self._agent_location[1])
        r = self.sense_radius
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                nx, ny = ax + dx, ay + dy
                if not (0 <= nx < self.size and 0 <= ny < self.size):
                    continue
                if self._is_obstacle_cell(nx, ny):
                    self.memory[nx, ny] = OBSTACLE
                else:
                    if (nx, ny) in self.visited:
                        self.memory[nx, ny] = VISITED
                    elif self.memory[nx, ny] == UNKNOWN:
                        self.memory[nx, ny] = FREE_UNVISITED

    def _build_local_map(self):
        K = self.local_view
        local = np.zeros((4, K, K), dtype=np.float32)
        ax, ay = int(self._agent_location[0]), int(self._agent_location[1])
        for i in range(K):
            for j in range(K):
                gx = ax + (i - self.local_half)
                gy = ay + (j - self.local_half)
                if not (0 <= gx < self.size and 0 <= gy < self.size):
                    # fora do grid e sempre obstaculo conhecido (parede)
                    local[1, i, j] = 1.0
                    continue
                code = self.memory[gx, gy]
                if code == VISITED:
                    local[0, i, j] = 1.0
                elif code == OBSTACLE:
                    local[1, i, j] = 1.0
                elif code == FREE_UNVISITED:
                    local[2, i, j] = 1.0
                else:  # UNKNOWN
                    local[3, i, j] = 1.0
        return local

    def _frontier_features(self):
        # Distancia normalizada para a celula livre nao visitada conhecida mais
        # proxima em cada direcao cardinal (E, N, W, S).
        # Se nao houver, retorna 0 (sinal vazio); valores maiores = mais proxima.
        ax, ay = int(self._agent_location[0]), int(self._agent_location[1])
        feats = np.zeros(4, dtype=np.float32)
        directions = [(1, 0), (0, -1), (-1, 0), (0, 1)]  # right, up, left, down
        max_dist = float(self.size)
        for k, (dx, dy) in enumerate(directions):
            nx, ny = ax + dx, ay + dy
            steps = 1
            while 0 <= nx < self.size and 0 <= ny < self.size:
                code = self.memory[nx, ny]
                if code == OBSTACLE:
                    break
                if code == FREE_UNVISITED:
                    # quanto mais proxima, maior o sinal
                    feats[k] = max(0.0, 1.0 - (steps - 1) / max_dist)
                    break
                nx += dx
                ny += dy
                steps += 1
        return feats

    def _get_obs(self):
        steps_left = max(0.0, 1.0 - self.count_steps / max(1, self.max_steps))
        return {
            "agent": np.array([
                self._agent_location[0] / self.size,
                self._agent_location[1] / self.size,
                self.coverage_ratio,
                steps_left,
            ], dtype=np.float32),
            "local_map": self._build_local_map(),
            "frontier": self._frontier_features(),
        }

    def _get_info(self):
        return {
            "coverage": self.coverage_ratio,
            "visited_cells": len(self.visited),
            "total_free_cells": self.total_free_cells,
            "steps": self.count_steps,
            "size": self.size,
        }

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.count_steps = 0
        self.obstacles_locations = []
        self.visited = set()
        self.memory = np.full((self.size, self.size), UNKNOWN, dtype=np.int8)

        self._agent_location = self.np_random.integers(0, self.size, size=2, dtype=int)

        for _ in range(self.obs_quantity):
            obstacle_location = self._agent_location.copy()
            while (np.array_equal(obstacle_location, self._agent_location) or
                   any(np.array_equal(obstacle_location, loc) for loc in self.obstacles_locations)):
                obstacle_location = self.np_random.integers(0, self.size, size=2, dtype=int)
            self.obstacles_locations.append(obstacle_location)

        self.visited.add(tuple(self._agent_location))
        self._sense()

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def step(self, action):
        direction = self._action_to_direction[action]
        old_location = self._agent_location.copy()

        self._agent_location = np.clip(
            self._agent_location + direction, 0, self.size - 1
        )

        if any(np.array_equal(self._agent_location, loc) for loc in self.obstacles_locations):
            self._agent_location = old_location

        self.count_steps += 1

        current_pos = tuple(self._agent_location)
        is_new_cell = current_pos not in self.visited
        stayed_in_place = np.array_equal(self._agent_location, old_location)

        reward = -0.1
        if stayed_in_place:
            reward -= 0.5
        elif is_new_cell:
            reward += 1.0
            self.visited.add(current_pos)
        else:
            reward -= 0.3

        self._sense()

        full_coverage = len(self.visited) >= self.total_free_cells
        terminated = full_coverage

        if full_coverage:
            reward += 10.0

        if self.count_steps >= self.max_steps and not terminated:
            truncated = True
            reward -= 5.0
        else:
            truncated = False

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, truncated, info

    def render(self):
        if self.render_mode == "rgb_array":
            return self._render_frame()

    def _render_frame(self):
        if self.window is None and self.render_mode == "human":
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode(
                (self.window_size, self.window_size)
            )
        if self.clock is None and self.render_mode == "human":
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface((self.window_size, self.window_size))
        canvas.fill((255, 255, 255))
        pix_square_size = self.window_size / self.size

        # celulas conhecidas livres em cinza claro (memoria sem visita)
        for x in range(self.size):
            for y in range(self.size):
                code = self.memory[x, y]
                if code == FREE_UNVISITED:
                    pygame.draw.rect(
                        canvas,
                        (220, 220, 220),
                        pygame.Rect(
                            (pix_square_size * x, pix_square_size * y),
                            (pix_square_size, pix_square_size),
                        ),
                    )

        # visitadas em verde claro
        for cell in self.visited:
            cell_arr = np.array(cell)
            pygame.draw.rect(
                canvas,
                (144, 238, 144),
                pygame.Rect(
                    pix_square_size * cell_arr,
                    (pix_square_size, pix_square_size),
                ),
            )

        # obstaculos em preto
        for obs in self.obstacles_locations:
            pygame.draw.rect(
                canvas,
                (0, 0, 0),
                pygame.Rect(
                    pix_square_size * obs,
                    (pix_square_size, pix_square_size),
                ),
            )

        # agente em azul
        pygame.draw.circle(
            canvas,
            (0, 0, 255),
            (self._agent_location + 0.5) * pix_square_size,
            pix_square_size / 3,
        )

        font = pygame.font.SysFont(None, 24)
        coverage_text = font.render(
            f"Coverage: {self.coverage_ratio:.1%} | Steps: {self.count_steps}",
            True, (0, 0, 0)
        )
        canvas.blit(coverage_text, (5, 5))

        for x in range(self.size + 1):
            pygame.draw.line(canvas, 0, (0, pix_square_size * x),
                             (self.window_size, pix_square_size * x), width=2)
            pygame.draw.line(canvas, 0, (pix_square_size * x, 0),
                             (pix_square_size * x, self.window_size), width=2)

        if self.render_mode == "human":
            self.window.blit(canvas, canvas.get_rect())
            pygame.event.pump()
            pygame.display.update()
            self.clock.tick(self.metadata["render_fps"])
        else:
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2)
            )

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
