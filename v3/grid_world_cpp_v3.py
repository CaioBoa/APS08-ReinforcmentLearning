from typing import Optional
import numpy as np
import gymnasium as gym

import pygame

#
# Coverage Path Planning v3:
#
# Sobre a v2, esta versao:
#   1) Aumenta o campo de visao (perception) para 5x5 (sense_radius = 2),
#      em vez de 3x3 (sense_radius = 1). Mantem observabilidade parcial.
#   2) Substitui a janela egocentrica 7x7 da v2 por um MAPA GLOBAL DINAMICO
#      egocentrico de tamanho fixo. O mapa real do agente cresce conforme
#      ele explora (visualmente equivale a "memoria que se expande"); para o
#      RL precisar de shape fixo, alocamos um canvas de tamanho
#      (2*MAX_SIZE - 1) por (2*MAX_SIZE - 1) e centralizamos o agente. Tudo
#      fora do grid real entra como obstaculo/parede; tudo nao percebido
#      ainda fica como UNKNOWN.
#
# Mantem-se o canal unico 'bloqueado' (parede e obstaculo iguais), conforme
# discutido: a CNN aprende topologia espacial sozinha; nao misturamos rotulo
# semantico que o ambiente nao distingue.
#
# Reward function = mesma da v1/v2:
#   - +1.0 nova celula
#   - -0.3 revisita
#   - -0.5 colisao
#   - -0.1 step penalty
#   - +10.0 full coverage
#   - -5.0 truncacao por max_steps
#

UNKNOWN = 0
FREE_UNVISITED = 1
OBSTACLE = 2
VISITED = 3


class GridWorldCPPv3Env(gym.Env):

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(
        self,
        render_mode=None,
        size: int = 5,
        obs_quantity: int = 3,
        max_steps: int = 200,
        max_grid_size: int = 20,
        sense_radius: int = 2,
    ):
        assert size <= max_grid_size, (
            f"size ({size}) maior que max_grid_size ({max_grid_size}); "
            "ajuste max_grid_size no construtor"
        )
        self.size = size
        self.window_size = 512
        self.obs_quantity = obs_quantity
        self.obstacles_locations = []
        self.count_steps = 0
        self.max_steps = max_steps

        self.max_grid_size = max_grid_size
        self.canvas_size = 2 * max_grid_size - 1   # tamanho do canvas egocentrico fixo
        self.canvas_center = max_grid_size - 1     # offset para centralizar o agente
        self.sense_radius = sense_radius

        self.visited = set()
        # mapa de memoria do agente: matriz size x size com codigos UNKNOWN/...
        self.memory = np.full((self.size, self.size), UNKNOWN, dtype=np.int8)

        self._agent_location = np.array([-1, -1], dtype=int)

        # Observacao composta:
        #   agent: (4,)  -> x_norm, y_norm, coverage, steps_remaining_norm
        #   global_map: (4, canvas_size, canvas_size) one-hot egocentrico
        #   frontier: (4,) -> distancia normalizada para a fronteira mais proxima
        #                     em cada direcao cardinal, calculada sobre o mapa
        #                     de memoria (respeita observabilidade parcial)
        self.observation_space = gym.spaces.Dict({
            "agent": gym.spaces.Box(
                low=np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32),
                high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
                dtype=np.float32,
            ),
            "global_map": gym.spaces.Box(
                low=0.0,
                high=1.0,
                shape=(4, self.canvas_size, self.canvas_size),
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
        # Atualiza mapa de memoria com base no que esta dentro do raio de percepcao.
        # sense_radius = 2 sensoreia uma janela 5x5 centrada no agente.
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

    def _build_global_map(self):
        K = self.canvas_size
        canvas = np.zeros((4, K, K), dtype=np.float32)
        # default = obstaculo (parede), depois sobrescreve onde estiver dentro do grid
        canvas[1, :, :] = 1.0

        ax, ay = int(self._agent_location[0]), int(self._agent_location[1])
        for x in range(self.size):
            for y in range(self.size):
                i = x - ax + self.canvas_center
                j = y - ay + self.canvas_center
                if not (0 <= i < K and 0 <= j < K):
                    continue
                # entra dentro do grid -> reseta canal 1 e pinta o estado correto
                canvas[1, i, j] = 0.0
                code = self.memory[x, y]
                if code == VISITED:
                    canvas[0, i, j] = 1.0
                elif code == OBSTACLE:
                    canvas[1, i, j] = 1.0
                elif code == FREE_UNVISITED:
                    canvas[2, i, j] = 1.0
                else:  # UNKNOWN
                    canvas[3, i, j] = 1.0
        return canvas

    def _frontier_features(self):
        # Distancia normalizada para a celula livre nao visitada conhecida mais
        # proxima em cada direcao cardinal (E, N, W, S), calculada APENAS sobre
        # o mapa de memoria.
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
            "global_map": self._build_global_map(),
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
