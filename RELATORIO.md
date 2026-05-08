# Relatório 

## Resumo executivo

A versão final **v4** atinge **≥ 98 % de Full Coverage Rate em todos os
três grids (5×5, 10×10 e 20×20)**, contra ≤ 76 % do baseline original em
5×5 e ≤ 64 % em 10×10. As tabelas e gráficos abaixo foram extraídos dos
JSONs de avaliação em [v{N}/results/](v2/results/) e dos
`progress.csv` em [v{N}/log/](v4/log/).

| Versão                     | 5×5             | 10×10           | 20×20           |
|----------------------------|-----------------|-----------------|-----------------|
| baseline (`gym_custom_env`) | ~76 %           | ~64 %           | não reportado   |
| v2 (egocêntrico 7×7 + CNN) | 94.2 ± 2.7 %    | 66.8 ± 2.6 %    | 15.0 ± 3.0 %    |
| v3 (mapa global 39×39)     | 43.6 ± 1.2 %    | 8.2 ± 1.7 %     | 0.2 ± 0.4 %     |
| **v4 (multi-stream + shaping + rejection)** | **98.8 ± 0.7 %** | **98.2 ± 0.7 %** | **99.0 ± 1.1 %** |

> Médias ± desvio sobre 5 execuções independentes de 100 episódios cada.

## 1. O problema

**Coverage Path Planning (CPP)**: o agente, em um GridWorld com obstáculos
aleatórios, precisa visitar todas as células livres. A observabilidade é
**parcial** — o agente não tem acesso ao mapa completo, apenas a uma
janela ao seu redor e à informação que acumular ao explorar. O ambiente
baseline (em [gym_custom_env/gymnasium_env/grid_world_cpp.py](gym_custom_env/gymnasium_env/grid_world_cpp.py))
expõe uma matriz 3×3 de vizinhança e a posição do agente.

A baseline (script
[gym_custom_env/train_grid_world_cpp.py](gym_custom_env/train_grid_world_cpp.py))
treina por 1 M timesteps com PPO `MultiInputPolicy` default e alcança o
desempenho citado, generalizando mal para grids maiores.

## 2. Visão geral das versões

```
Atividade7/
├── gym_custom_env/   # baseline (referência)
├── v2/               # entrega principal
├── v3/               # mapa global padded + FoV 5x5
└── v4/               # versão final
```

Cada `v{N}/` segue o mesmo modelo de organização:
`grid_world_cpp_v{N}.py` (env), `cpp_feature_extractor[_v{N}].py` (CNN),
`train_grid_world_cpp_v{N}.py` (treino + curriculum), `evaluate_all.py`
(avaliação) e `test_environment.py` (testes unitários). Detalhes em
[README.md](README.md).

## 3. Estratégias por versão

### 3.1 Baseline `gym_custom_env`

- **Observação** (`Dict`):
  - `agent`: `[x/dim, y/dim, coverage_ratio]` — `(3,)`
  - `neighbors`: matriz **3×3** com códigos `0=livre`, `1=obstáculo/parede`, `2=visitada` — `(3,3)`
- **Reward**:
  - +1.0 célula nova
  - −0.3 revisita
  - −0.5 colisão (obstáculo ou parede)
  - −0.1 step
  - +10 cobertura completa
  - −5 truncação por `max_steps`
- **Algoritmo**: PPO (Stable Baselines 3) com `MultiInputPolicy` default
  (MLP que concatena tudo). `ent_coef = 0.05`, lr default, 1 M timesteps.
- **Treino**: apenas no 5×5 (sem curriculum).

### 3.2 v2 — Janela egocêntrica 7×7 + CNN + curriculum

Implementada em [v2/grid_world_cpp_v2.py](v2/grid_world_cpp_v2.py).

- **Observação**:
  - `agent`: `[x/dim, y/dim, coverage, steps_remaining]` — `(4,)`
  - `local_map`: janela egocêntrica **7×7 com 4 canais one-hot**
    (visitada / obstáculo-ou-parede / livre conhecida / desconhecida) —
    `(4, 7, 7)`. Lê de um **mapa de memória persistente** atualizado pelo
    raio de percepção `sense_radius=1` (3×3) — observabilidade parcial
    preservada.
  - `frontier`: 4 features cardeais (E, N, W, S) — distância normalizada
    para a célula livre não visitada conhecida mais próxima naquela
    direção — `(4,)`
- **Reward**: igual ao baseline.
- **Algoritmo**: PPO + extrator CNN customizado
  ([v2/cpp_feature_extractor.py](v2/cpp_feature_extractor.py)) — 2 conv
  3×3 sem stride seguidos de projeção linear, agente e fronteira passam
  por outra projeção, concatena no final. `MultiInputPolicy`.
- **Treino**: curriculum **5 → 10 → 20** com transfer via `PPO.load`
  (timesteps 600 k / 1.5 M / 3 M ≈ 5.1 M total). `ent_coef` decai por fase
  (0.02 → 0.01 → 0.005).

### 3.3 v3 — Mapa global dinâmico padded + FoV 5×5

Implementada em [v3/grid_world_cpp_v3.py](v3/grid_world_cpp_v3.py).

- **Observação**:
  - `agent`: `(4,)` — igual à v2
  - `global_map`: **mapa global egocêntrico padded** de tamanho fixo
    `(2·MAX_SIZE − 1) × (2·MAX_SIZE − 1)` = **39×39** (com `MAX_SIZE=20`)
    e 4 canais one-hot. Tudo fora do grid real entra como obstáculo;
    células ainda não percebidas ficam `unknown` — preserva
    observabilidade parcial.
  - `frontier`: `(4,)` cardeais — igual à v2
- **Reward**: igual ao baseline.
- **Sensor**: aumentado para **5×5** (`sense_radius=2`).
- **Algoritmo**: PPO + extrator CNN com 3 convoluções `stride=2` para
  reduzir o canvas 39×39 a 5×5 antes da projeção linear
  ([v3/cpp_feature_extractor_v3.py](v3/cpp_feature_extractor_v3.py)).
- **Treino**: mesmo curriculum da v2 (5.1 M total).

### 3.4 v4 — Observação multi-stream + shaping + rejection sampling

Implementada em [v4/grid_world_cpp_v4.py](v4/grid_world_cpp_v4.py).

- **Observação**:
  - `local_map`: janela egocêntrica **5×5 com 3 canais one-hot**
    (obstáculo-ou-parede / visitada / livre) — `(3, 5, 5)`
  - `visited_pooled`: **memória global pooleada** `(2, 8, 8)`
    size-invariante via *max-pool* (5/10/20 mapeiam todos para 8×8) —
    canal 0 = células visitadas, canal 1 = posição one-hot do agente
  - `frontier`: `(3,)` — `(Δx_norm, Δy_norm, dist_norm)` apontando para a
    fronteira mais próxima via **BFS sobre obstáculos vistos**
    (`_seen_obstacles`), respeitando observabilidade parcial
  - `coverage`: `(1,)` razão de cobertura
  - `progress`: `(1,)` `count_steps / max_steps`
  - `trail`: `(8, 2)` últimas 8 posições normalizadas — anti-loops
    curtos sem precisar de LSTM
- **Reward**: base igual ao baseline **mais reward shaping potential-based**
  (Ng et al. 1999) com `φ(s) = −d_BFS(s, fronteira)`, `r' = r + γ·φ(s')
  − φ(s)`, `φ(terminal) = 0`. Mantém otimalidade da política mas dá sinal
  denso para se aproximar da fronteira.
- **Layouts (`reset()`)**: **rejection sampling de até 200 tentativas**
  até o BFS perfect-info confirmar que todas as células livres são
  alcançáveis a partir da posição inicial — elimina o teto estrutural de
  bolsões inalcançáveis. Validado pelo
  [v4/oracle.py](v4/oracle.py): com rejection ativo, oracle perfect-info
  bate **100 % de cobertura nos três grids**.
- **Algoritmo**: PPO + **extrator dual-stream CNN**
  ([v4/cpp_feature_extractor_v4.py](v4/cpp_feature_extractor_v4.py)) —
  duas CNNs paralelas (`local_cnn` para 5×5, `visited_cnn` para 8×8)
  com `GroupNorm(1, C)` em vez de BatchNorm (PPO coleta poucas amostras
  por step), projeções com `LayerNorm`, e uma terceira projeção para os
  escalares. `AdamW` com `weight_decay=1e-4`, `gamma=0.995`,
  `learning_rate` com decay linear, `n_steps=1024`, `batch_size=256`,
  `n_epochs=10`.
- **Treino**: curriculum 5 → 10 → 20 com **value head reset** entre
  estágios (returns escalam com horizonte; reset preserva a policy mas
  recalibra o value head). **Entropy schedule linear** dentro de cada
  fase (0.05→0.02 / 0.03→0.015 / 0.02→0.01). Domain randomization
  opcional na fase 20×20 (`obs_quantity_range=(40, 60)`). Total efetivo
  ~8 M timesteps (1 M + 4 M + 3 M).
- **Robustez operacional**: `CheckpointCallback` salvando a cada 1 M
  timesteps em `data/checkpoints/<tag>/`, e `PlasticityCallback` logando
  weight norm e dormant ratio por bloco da rede para diagnóstico de
  transfer entre estágios.

## 4. Comparação consolidada das estratégias

### 4.1 Representação de estado

| Aspecto                      | gym_custom_env | v2                          | v3                          | v4                                   |
|------------------------------|----------------|-----------------------------|-----------------------------|--------------------------------------|
| Vizinhança local             | 3×3 (escalar)  | 7×7, 4 canais               | 5×5 percepção               | 5×5, 3 canais one-hot                |
| Memória persistente          | não            | mapa `size×size` interno    | mapa global padded fixo 39×39 | mapa pooleado **8×8 size-invariante** |
| Sinal de fronteira           | não            | 4 features cardeais         | embutido no mapa global     | **BFS** sobre obstáculos vistos      |
| Trajetória recente           | não            | não                         | não                         | trail das últimas 8 posições         |
| Tamanho da observação        | size-dependente | size-invariant             | size-invariant (caro)       | size-invariant (barato)              |

### 4.2 Reward

| Aspecto                | gym_custom_env / v2 / v3 | v4                       |
|------------------------|--------------------------|--------------------------|
| Base (+1/−0.3/−0.5/−0.1/+10/−5) | sim               | sim                      |
| Shaping potential-based       | não                | sim, `φ = −d_BFS`        |

### 4.3 Arquitetura

| Aspecto              | gym_custom_env  | v2                   | v3                            | v4                              |
|----------------------|-----------------|----------------------|-------------------------------|---------------------------------|
| Política             | MLP padrão      | CNN customizada (1 stream)  | CNN strided (1 stream)        | **Dual-stream CNN**             |
| Normalização         | nenhuma         | nenhuma              | nenhuma                       | GroupNorm + LayerNorm           |
| Optimizer            | Adam            | Adam                 | Adam                          | **AdamW** (`weight_decay=1e-4`) |
| `gamma`              | 0.99            | 0.99                 | 0.99                          | 0.995                           |

### 4.4 Treino

| Aspecto                      | gym_custom_env | v2          | v3          | v4                          |
|------------------------------|----------------|-------------|-------------|-----------------------------|
| Curriculum 5 → 10 → 20       | não            | sim         | sim         | sim                         |
| Transfer entre fases         | não            | `PPO.load`  | `PPO.load`  | `PPO.load` + **value head reset** |
| Entropy schedule             | constante      | constante / fase | constante / fase | **linear schedule por fase** |
| Learning rate                | constante      | constante   | constante   | linear decay                |
| Domain randomization         | não            | não         | não         | sim, fase 20×20             |
| Validação MDP (oracle)       | não            | não         | não         | sim                         |
| Checkpointing periódico      | não            | não         | não         | sim, a cada 1 M ts          |
| Total timesteps              | 1 M            | 5.1 M       | 5.1 M       | ~8 M (1 M + 4 M + 3 M)      |

## 5. Resultados de avaliação

Cada modelo foi avaliado pelo respectivo `evaluate_all.py` rodando
**5 execuções de 100 episódios** por grid, com seeds reprodutíveis.

### 5.1 Full Coverage Rate (% de episódios que cobriram 100 %)

| Versão | 5×5            | 10×10          | 20×20          |
|--------|----------------|----------------|----------------|
| v2     | 94.2 ± 2.7 %   | 66.8 ± 2.6 %   | 15.0 ± 3.0 %   |
| v3     | 43.6 ± 1.2 %   | 8.2 ± 1.7 %    | 0.2 ± 0.4 %    |
| **v4** | **98.8 ± 0.7 %** | **98.2 ± 0.7 %** | **99.0 ± 1.1 %** |

![Full Coverage Rate](results/eval_full_coverage.png)

### 5.2 Cobertura média (% das células visitadas no episódio)

| Versão | 5×5             | 10×10            | 20×20            |
|--------|-----------------|------------------|------------------|
| v2     | 99.7 ± 0.1 %    | 99.05 ± 0.5 %    | 98.45 ± 0.5 %    |
| v3     | 92.6 ± 0.5 %    | 92.21 ± 1.1 %    | 95.21 ± 0.6 %    |
| **v4** | **99.93 ± 0.05 %** | **99.97 ± 0.01 %** | **99.99 ± 0.01 %** |

![Average Coverage](results/eval_avg_coverage.png)

### 5.3 Distribuição da Full Coverage Rate (variância entre runs)

![Distribuição Full Rate](results/eval_full_rate_distribution.png)

### 5.4 Steps médios por episódio

| Versão | 5×5    | 10×10   | 20×20    |
|--------|--------|---------|----------|
| v2     | 45.4   | 249.0   | 770.6    |
| v3     | 133.7  | 383.7   | 799.9    |
| **v4** | **30.5** | **148.8** | **622.4** |

![Steps Médios](results/eval_avg_steps.png)

## 6. Análise das curvas de treinamento

### 6.1 Recompensa média por episódio

![ep_rew_mean](results/learning_rollout_ep_rew_mean.png)

Apenas a v4 envolve o env em `Monitor` durante o treino, então
`rollout/ep_rew_mean` aparece somente para a v4 — a curva mostra o **salto
da fase 1 → 2 → 3** com value head reset entre estágios. Nos primeiros
rollouts da fase 2 a recompensa cai temporariamente (transfer adapta-se
ao novo grid maior) e depois sobe acima do platô da fase 1.

### 6.2 Comprimento médio do episódio

![ep_len_mean](results/learning_rollout_ep_len_mean.png)

### 6.3 Explained variance e value loss

![explained_variance](results/learning_train_explained_variance.png)
![value_loss](results/learning_train_value_loss.png)

### 6.4 Entropy loss

![entropy_loss](results/learning_train_entropy_loss.png)

> Variaões nos gráficos referentes a como foram salvos os resultados de treino, com v4 salvando a cada novo grid a partir do timestep 0, enquanto v2 e v3 mantinham os timesteps das runs passadas.

### 6.5 Tempo de treino (CPU)

| Versão | 5×5    | 10×10   | 20×20    | Total       |
|--------|--------|---------|----------|-------------|
| v2     | 400 s  | 1 201 s | 5 172 s  | 1 h 53 min  |
| v3     | 1 419 s | 2 881 s | 7 110 s | 3 h 10 min  |
| **v4** | 1 813 s | 4 721 s | 3 470 s | 2 h 47 min  |

## 7. Demonstração da v4

| Métrica                | 5×5   | 10×10  | 20×20  |
|------------------------|-------|--------|--------|
| Full Coverage Rate (%) | 98.8  | 98.2   | 99.0   |
| Avg Coverage (%)       | 99.93 | 99.97  | 99.99  |
| Avg Steps              | 30.5  | 148.8  | 622.4  |
| Episódios avaliados    | 500   | 500    | 500    |
