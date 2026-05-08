"""Oracle solver -- verifica o teto de cobertura.

Roda, em N layouts:
  1) Connectivity check (perfect-info): fracao de celulas livres alcancaveis
     a partir do agente. Se < 1.0, ha bolsoes inalcancaveis -> teto estrutural.
  2) Greedy frontier oracle (visibilidade parcial): agente que conhece
     apenas os obstaculos vistos e segue gulosamente para a fronteira mais
     proxima. Limite superior atingivel sob mesma visibilidade.

Saida: full coverage rate dos dois testes; gap = perda por visibilidade
parcial vs estrutura do MDP.
"""
from __future__ import annotations

import argparse
import json
from collections import deque
from typing import Optional

import gymnasium as gym

from grid_world_cpp_v4 import GridWorldCPPv4Env


SIZE_DEFAULTS = {
    5:  {"obs_quantity": 3,  "max_steps": 100},
    10: {"obs_quantity": 12, "max_steps": 600},
    20: {"obs_quantity": 50, "max_steps": 2400},
}


def connectivity_ratio(env: GridWorldCPPv4Env) -> float:
    obstacles = env._obstacles_set
    ax, ay = int(env._agent_location[0]), int(env._agent_location[1])
    size = env.size

    queue = deque([(ax, ay)])
    visited = {(ax, ay)}
    while queue:
        cx, cy = queue.popleft()
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            if (0 <= nx < size and 0 <= ny < size
                    and (nx, ny) not in obstacles
                    and (nx, ny) not in visited):
                visited.add((nx, ny))
                queue.append((nx, ny))

    total_free = size * size - len(obstacles)
    if total_free == 0:
        return 1.0
    return len(visited) / total_free


def oracle_action(env: GridWorldCPPv4Env) -> Optional[int]:
    """Proxima acao na trajetoria mais curta para a fronteira mais proxima."""
    ax, ay = int(env._agent_location[0]), int(env._agent_location[1])
    visited = env.visited
    seen_obstacles = env._seen_obstacles
    size = env.size

    parent = {(ax, ay): None}
    queue = deque([(ax, ay)])
    target = None

    while queue:
        cx, cy = queue.popleft()
        if (cx, cy) not in visited and (cx, cy) not in seen_obstacles:
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                if (cx + dx, cy + dy) in visited:
                    target = (cx, cy)
                    break
            if target is not None:
                break
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nx, ny = cx + dx, cy + dy
            if (0 <= nx < size and 0 <= ny < size
                    and (nx, ny) not in seen_obstacles
                    and (nx, ny) not in parent):
                parent[(nx, ny)] = (cx, cy)
                queue.append((nx, ny))

    if target is None:
        return None  # cobertura completa do conhecido

    # reconstroi trajetoria do target ate a posicao do agente
    path = []
    cur = target
    while cur is not None and cur != (ax, ay):
        path.append(cur)
        cur = parent[cur]
    if not path:
        return None
    nxt = path[-1]
    dx, dy = nxt[0] - ax, nxt[1] - ay
    if dx == 1:
        return 0  # right
    if dy == -1:
        return 1  # up
    if dx == -1:
        return 2  # left
    if dy == 1:
        return 3  # down
    return None


def run_oracle(size: int, episodes: int = 100, base_seed: int = 10000,
               enforce_connectivity: bool = True) -> dict:
    cfg = SIZE_DEFAULTS[size]

    full_count = 0
    coverage_total = 0.0
    connectivity_total = 0.0

    for ep in range(episodes):
        env = GridWorldCPPv4Env(
            size=size,
            obs_quantity=cfg["obs_quantity"],
            max_steps=cfg["max_steps"],
            shaping_enabled=False,  # oracle nao usa reward
            enforce_connectivity=enforce_connectivity,
        )
        obs, info = env.reset(seed=base_seed + ep)
        connectivity_total += connectivity_ratio(env)

        terminated = truncated = False
        while not (terminated or truncated):
            a = oracle_action(env)
            if a is None:
                break  # nao ha mais fronteira conhecida
            obs, _, terminated, truncated, info = env.step(a)

        coverage_total += info["coverage"]
        if info["coverage"] >= 1.0 - 1e-6:
            full_count += 1
        env.close()

    return {
        "size": size,
        "episodes": episodes,
        "full_coverage_rate": 100 * full_count / episodes,
        "average_coverage": 100 * coverage_total / episodes,
        "average_connectivity": 100 * connectivity_total / episodes,
    }


def main():
    parser = argparse.ArgumentParser(description="Oracle sanity check para CPP v4")
    parser.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--no-rejection", action="store_true",
                        help="Desliga rejection sampling (testa distribuicao legacy)")
    parser.add_argument("--json", action="store_true", help="Saida em JSON")
    args = parser.parse_args()

    out = []
    for size in args.sizes:
        res = run_oracle(
            size=size,
            episodes=args.episodes,
            base_seed=args.seed,
            enforce_connectivity=not args.no_rejection,
        )
        out.append(res)

    if args.json:
        print(json.dumps(out, indent=2))
    else:
        print(f"\n{'size':>5} | {'connectivity':>14} | {'full_cov':>10} | {'avg_cov':>9}")
        print("-" * 50)
        for r in out:
            print(
                f"{r['size']:>5} | {r['average_connectivity']:>13.2f}% | "
                f"{r['full_coverage_rate']:>9.2f}% | {r['average_coverage']:>8.2f}%"
            )


if __name__ == "__main__":
    main()
