"""Coverage Path Planning v4.

Sobre as versoes anteriores, esta combina:

1) Visao egocentrica local 5x5 com 3 canais one-hot (obstaculo / visitada / livre).
2) Memoria global pooleada de tamanho fixo 8x8 (size-invariant), 2 canais
   (visitadas max-pool + posicao do agente one-hot pooleada).
3) Feature de fronteira via BFS sobre obstaculos JA VISTOS pelo agente
   (visibilidade parcial), retornando (dx_norm, dy_norm, dist_norm) que
   apontam para a celula livre nao-visitada com vizinho visitado mais
   proxima.
4) Trail das ultimas 8 posicoes do agente (anti-loops curtos sem precisar
   de LSTM).
5) Reward shaping potential-based (Ng et al. 1999) com phi(s) = -d_BFS(s):
        r' = r + gamma * phi(s') - phi(s)
   phi(terminal) = 0, preserva otimalidade.
6) Rejection sampling no reset(): rejeita layouts onde existam bolsoes
   inalcancaveis (BFS perfect-info nao alcanca todas as celulas livres),
   eliminando o teto estrutural.
7) Domain randomization opcional de obs_quantity por episodio.
"""
from __future__ import annotations

import warnings
from collections import deque
from typing import Optional, Tuple

import numpy as np
import gymnasium as gym

import pygame

try:
    import pygame.font as _pygame_font  # noqa: F401
    _PYGAME_FONT_OK = True
except (ImportError, ModuleNotFoundError):
    _PYGAME_FONT_OK = False
    warnings.filterwarnings(
        "ignore", category=RuntimeWarning, message=r"use font: .*"
    )


class GridWorldCPPv4Env(gym.Env):

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    DEFAULT_WINDOW_RADIUS = 2   # window 5x5
    GLOBAL_MAP_SIDE = 8         # pooled memory side (fixed)
    TRAIL_LEN = 8

    def __init__(
        self,
        render_mode: Optional[str] = None,
        size: int = 5,
        obs_quantity: int = 3,
        max_steps: int = 200,
        window_radius: int = DEFAULT_WINDOW_RADIUS,
        shaping_enabled: bool = True,
        shaping_gamma: float = 0.995,
        shaping_scale: float = 1.0,
        obs_quantity_range: Optional[Tuple[int, int]] = None,
        enforce_connectivity: bool = True,
    ):
        self.size = size
        self.window_size = 512
        self.obs_quantity = obs_quantity
        self.obs_quantity_range = obs_quantity_range
        self.enforce_connectivity = enforce_connectivity
        self.obstacles_locations = []
        self.count_steps = 0
        self.max_steps = max_steps
        self.count_revisits = 0

        self.window_radius = window_radius
        self.K = 2 * window_radius + 1

        self.shaping_enabled = shaping_enabled
        self.shaping_gamma = shaping_gamma
        self.shaping_scale = shaping_scale

        self.visited = set()

        self.trail_len = self.TRAIL_LEN
        self._trail: deque = deque(maxlen=self.trail_len)

        self._agent_location = np.array([-1, -1], dtype=int)
        self._frontier_info = (0.0, 0.0, 0.0, 0)
        self._potential_cached = 0.0

        self.F = self.GLOBAL_MAP_SIDE
        self.observation_space = gym.spaces.Dict({
            "local_map": gym.spaces.Box(
                low=0.0, high=1.0,
                shape=(3, self.K, self.K), dtype=np.float32,
            ),
            "visited_pooled": gym.spaces.Box(
                low=0.0, high=1.0,
                shape=(2, self.F, self.F), dtype=np.float32,
            ),
            "coverage": gym.spaces.Box(
                low=0.0, high=1.0, shape=(1,), dtype=np.float32,
            ),
            "frontier": gym.spaces.Box(
                low=-1.0, high=1.0, shape=(3,), dtype=np.float32,
            ),
            "progress": gym.spaces.Box(
                low=0.0, high=1.0, shape=(1,), dtype=np.float32,
            ),
            "trail": gym.spaces.Box(
                low=-1.0, high=1.0,
                shape=(self.trail_len, 2), dtype=np.float32,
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

        self._obstacles_set: set = set()
        self._seen_obstacles: set = set()

    # ----- Properties --------------------------------------------------

    @property
    def total_free_cells(self) -> int:
        return self.size * self.size - len(self.obstacles_locations)

    @property
    def coverage_ratio(self) -> float:
        return len(self.visited) / self.total_free_cells if self.total_free_cells > 0 else 1.0

    # ----- Visibility helpers ------------------------------------------

    def _update_seen_obstacles(self) -> None:
        """Adiciona ao _seen_obstacles os obstaculos dentro da janela KxK."""
        r = self.window_radius
        ax, ay = int(self._agent_location[0]), int(self._agent_location[1])
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                gx, gy = ax + dj, ay + di
                if 0 <= gx < self.size and 0 <= gy < self.size and \
                        (gx, gy) in self._obstacles_set:
                    self._seen_obstacles.add((gx, gy))

    def _compute_frontier_info(self) -> Tuple[float, float, float, float]:
        """BFS sobre o terreno conhecido ate a fronteira mais proxima.

        Bloqueia em obstaculos VISTOS (visibilidade parcial). Retorna
        (dx_norm, dy_norm, dist_norm, dist_raw).
        """
        if len(self.visited) >= self.total_free_cells:
            return 0.0, 0.0, 0.0, float("inf")

        size = self.size
        seen_obstacles = self._seen_obstacles
        visited = self.visited

        ax, ay = int(self._agent_location[0]), int(self._agent_location[1])

        queue = deque()
        queue.append((ax, ay, 0))
        seen = {(ax, ay)}

        target = None
        target_dist = 0
        while queue:
            cx, cy, d = queue.popleft()
            if (cx, cy) not in visited and (cx, cy) not in seen_obstacles:
                # fronteira: livre nao-visitada com vizinho visitado
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    if (cx + dx, cy + dy) in visited:
                        target = (cx, cy)
                        target_dist = d
                        break
                if target is not None:
                    break

            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if (0 <= nx < size and 0 <= ny < size
                        and (nx, ny) not in seen_obstacles
                        and (nx, ny) not in seen):
                    seen.add((nx, ny))
                    queue.append((nx, ny, d + 1))

        if target is None:
            return 0.0, 0.0, 0.0, float("inf")

        tx, ty = target
        dx_norm = max(-1.0, min(1.0, (tx - ax) / size))
        dy_norm = max(-1.0, min(1.0, (ty - ay) / size))
        dist_norm = min(1.0, target_dist / (2 * size))
        return dx_norm, dy_norm, dist_norm, float(target_dist)

    def _potential(self) -> float:
        """phi(s) = -d_BFS(agent, frontier). Mais perto = melhor."""
        if not self.shaping_enabled:
            return 0.0
        dist_raw = self._frontier_info[3]
        if dist_raw == float("inf"):
            return 0.0
        return -self.shaping_scale * dist_raw

    # ----- Observation builders ----------------------------------------

    def _build_visited_pooled(self) -> np.ndarray:
        """Memoria pooleada (2, F, F): visitadas max-pool + posicao agente.

        Tamanho F fixo (size-invariant): mapeia (sx, sy) -> (sx*F//size,
        sy*F//size).
        """
        F = self.F
        size = self.size
        out = np.zeros((2, F, F), dtype=np.float32)

        for (sx, sy) in self.visited:
            ti = (sy * F) // size
            tj = (sx * F) // size
            out[0, ti, tj] = 1.0

        ax, ay = int(self._agent_location[0]), int(self._agent_location[1])
        out[1, (ay * F) // size, (ax * F) // size] = 1.0
        return out

    def _build_local_map(self) -> np.ndarray:
        """Tensor egocentrico KxK one-hot. Out-of-bounds vai em canal 0."""
        K = self.K
        r = self.window_radius
        local = np.zeros((3, K, K), dtype=np.float32)

        ax, ay = int(self._agent_location[0]), int(self._agent_location[1])
        for di in range(-r, r + 1):
            for dj in range(-r, r + 1):
                i = di + r
                j = dj + r
                gx, gy = ax + dj, ay + di
                if not (0 <= gx < self.size and 0 <= gy < self.size):
                    local[0, i, j] = 1.0
                elif (gx, gy) in self._obstacles_set:
                    local[0, i, j] = 1.0
                elif (gx, gy) in self.visited:
                    local[1, i, j] = 1.0
                else:
                    local[2, i, j] = 1.0
        return local

    def _build_trail(self) -> np.ndarray:
        """Trail right-aligned das ultimas TRAIL_LEN posicoes (-1 = vazio)."""
        L = self.trail_len
        size_norm = max(1, self.size)
        out = np.full((L, 2), -1.0, dtype=np.float32)
        n = len(self._trail)
        for i, (px, py) in enumerate(self._trail):
            slot = L - n + i
            out[slot, 0] = px / size_norm
            out[slot, 1] = py / size_norm
        return out

    def _get_obs(self) -> dict:
        dx, dy, dist_norm, _ = self._frontier_info
        progress = (self.count_steps / max(1, self.max_steps)) if self.max_steps > 0 else 0.0
        return {
            "local_map": self._build_local_map(),
            "visited_pooled": self._build_visited_pooled(),
            "coverage": np.array([self.coverage_ratio], dtype=np.float32),
            "frontier": np.array([dx, dy, dist_norm], dtype=np.float32),
            "progress": np.array([min(1.0, progress)], dtype=np.float32),
            "trail": self._build_trail(),
        }

    def _get_info(self) -> dict:
        return {
            "coverage": self.coverage_ratio,
            "visited_cells": len(self.visited),
            "total_free_cells": self.total_free_cells,
            "steps": self.count_steps,
            "size": self.size,
            "revisits": self.count_revisits,
            "repeat_ratio": (self.count_revisits / self.count_steps
                             if self.count_steps > 0 else 0.0),
        }

    # ----- Connectivity check (perfect-info BFS) -----------------------

    def _all_free_cells_reachable(self, agent_tuple: Tuple[int, int]) -> bool:
        """Todas as celulas livres alcancaveis a partir de agent_tuple?"""
        size = self.size
        obstacles = self._obstacles_set
        total_free = size * size - len(obstacles)
        queue = deque([agent_tuple])
        seen = {agent_tuple}
        while queue:
            cx, cy = queue.popleft()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if (0 <= nx < size and 0 <= ny < size
                        and (nx, ny) not in obstacles
                        and (nx, ny) not in seen):
                    seen.add((nx, ny))
                    queue.append((nx, ny))
        return len(seen) >= total_free

    # ----- API ---------------------------------------------------------

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        super().reset(seed=seed)
        self.count_steps = 0
        self.count_revisits = 0
        self._seen_obstacles = set()
        self.visited = set()
        self._trail.clear()

        if self.obs_quantity_range is not None:
            lo, hi = self.obs_quantity_range
            target_quantity = int(self.np_random.integers(lo, hi + 1))
        else:
            target_quantity = self.obs_quantity

        max_layout_resamples = 200 if self.enforce_connectivity else 1
        agent_tuple = (-1, -1)
        for _ in range(max_layout_resamples):
            self.obstacles_locations = []
            self._obstacles_set = set()

            self._agent_location = self.np_random.integers(0, self.size, size=2, dtype=int)
            agent_tuple = (int(self._agent_location[0]), int(self._agent_location[1]))

            attempts = 0
            max_attempts = 1000
            while len(self.obstacles_locations) < target_quantity and attempts < max_attempts:
                cand = self.np_random.integers(0, self.size, size=2, dtype=int)
                cand_tuple = (int(cand[0]), int(cand[1]))
                if cand_tuple != agent_tuple and cand_tuple not in self._obstacles_set:
                    self.obstacles_locations.append(cand)
                    self._obstacles_set.add(cand_tuple)
                attempts += 1

            if not self.enforce_connectivity:
                break
            if self._all_free_cells_reachable(agent_tuple):
                break

        self._trail.append(agent_tuple)
        self.visited.add(agent_tuple)

        self._update_seen_obstacles()

        self._frontier_info = self._compute_frontier_info()
        self._potential_cached = self._potential()

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self._render_frame()

        return observation, info

    def step(self, action):
        direction = self._action_to_direction[action]
        old_location = self._agent_location.copy()

        new_location = np.clip(
            self._agent_location + direction, 0, self.size - 1
        )

        new_tuple = (int(new_location[0]), int(new_location[1]))
        if new_tuple in self._obstacles_set:
            self._agent_location = old_location
        else:
            self._agent_location = new_location

        self.count_steps += 1
        self._trail.append((int(self._agent_location[0]),
                            int(self._agent_location[1])))

        current_pos = (int(self._agent_location[0]), int(self._agent_location[1]))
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
            self.count_revisits += 1

        full_coverage = len(self.visited) >= self.total_free_cells
        terminated = full_coverage
        if full_coverage:
            reward += 10.0

        if self.count_steps >= self.max_steps and not terminated:
            truncated = True
            reward -= 5.0
        else:
            truncated = False

        # Atualiza obstaculos vistos antes de recomputar fronteira
        self._update_seen_obstacles()

        # Potential-based shaping (Ng et al. 1999)
        self._frontier_info = self._compute_frontier_info()
        if terminated or truncated:
            phi_next = 0.0
        else:
            phi_next = self._potential()
        if self.shaping_enabled:
            reward = reward + self.shaping_gamma * phi_next - self._potential_cached
        self._potential_cached = phi_next

        observation = self._get_obs()
        info = self._get_info()
        info["frontier_distance"] = self._frontier_info[3]

        if self.render_mode == "human":
            self._render_frame()

        return observation, reward, terminated, truncated, info

    # ----- Rendering ---------------------------------------------------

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

        for cell in self.visited:
            cell_arr = np.array(cell)
            pygame.draw.rect(
                canvas, (144, 238, 144),
                pygame.Rect(pix_square_size * cell_arr,
                            (pix_square_size, pix_square_size)),
            )

        for obs in self.obstacles_locations:
            pygame.draw.rect(
                canvas, (0, 0, 0),
                pygame.Rect(pix_square_size * obs,
                            (pix_square_size, pix_square_size)),
            )

        pygame.draw.circle(
            canvas, (0, 0, 255),
            (self._agent_location + 0.5) * pix_square_size,
            pix_square_size / 3,
        )

        if _PYGAME_FONT_OK:
            try:
                font = pygame.font.SysFont(None, 24)
                coverage_text = font.render(
                    f"Coverage: {self.coverage_ratio:.1%} | Steps: {self.count_steps}",
                    True, (0, 0, 0),
                )
                canvas.blit(coverage_text, (5, 5))
            except Exception:
                pass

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
