# Atividade 7 — Coverage Path Planning generalizável

Implementação do problema de **Coverage Path Planning** (CPP) com PPO em
ambientes GridWorld de tamanhos 5x5, 10x10 e 20x20, com observabilidade
parcial.

## Estrutura do repositório

```
Atividade7/
├── README.md                # este arquivo
├── requirements.txt         # dependências unificadas
├── .gitignore
├── gym_custom_env/          # repositório de referência (handout original)
├── v2/                      
├── v3/                      
└── v4/                      
```

A pasta `gym_custom_env/` contém o ambiente baseline (`grid_world_cpp.py`)
e o script de treino baseline (`train_grid_world_cpp.py`) -- usados apenas
como referência comparativa. As entregas estão em `v2/`, `v3/` e `v4/`.

## Modelo padrão dos diretórios v2 / v3 / v4

| Arquivo | Função |
|---|---|
| `grid_world_cpp_v{N}.py` | Implementação do ambiente Gymnasium customizado. Define `observation_space`, `action_space`, função de reward, `reset` e `step`. |
| `cpp_feature_extractor[_v{N}].py` | Extrator de features CNN/MLP customizado para a `MultiInputPolicy` do PPO. |
| `train_grid_world_cpp_v{N}.py` | Script principal: treino, transfer learning, curriculum, teste e renderização de episódios. Os hiperparâmetros estão centralizados em `PHASE_CONFIG` (v2/v3) ou `SIZE_DEFAULTS` + `_ppo_kwargs()` (v4) no topo do arquivo. |
| `evaluate_all.py` | Avaliação automática do modelo nos três tamanhos de grid. Imprime tabela markdown pronta para o relatório. |
| `test_environment.py` | Testes unitários (`unittest`) -- shapes da observação, comportamento do reset/step, transfer learning entre grids, etc. |

A v4 inclui dois arquivos extras:

| Arquivo | Função |
|---|---|
| `plasticity_callback.py` | Callback de diagnóstico durante o treino: weight norm e dormant ratio por bloco da rede. Útil para detectar perda de plasticidade no transfer entre estágios. |
| `oracle.py` | Oracle de referência: BFS perfect-info para validação da conectividade do layout, e política greedy de fronteira sob visibilidade parcial. Define o **teto atingível** por qualquer política RL no ambiente. |

## Como rodar

### Instalação

```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### Treino

Cada versão tem o seu CLI; os comandos abaixo seguem o formato comum.

```bash
cd v4   # ou v2 / v3

# Curriculum 5x5 -> 10x10 -> 20x20 com transfer learning
python train_grid_world_cpp_v4.py curriculum                 # full (9M timesteps)
python train_grid_world_cpp_v4.py curriculum --total-multiplier 0.05   # smoke test

# Treino de um único estágio
python train_grid_world_cpp_v4.py train --size 5 --steps 500000

# Transfer learning manual
python train_grid_world_cpp_v4.py train --size 10 --steps 1000000 \
    --init data/<modelo_5x5>.zip --reset-value-head
```

Em `v2/` e `v3/` o subcomando equivalente é:

```bash
python train_grid_world_cpp_v{N}.py train --phase all
python train_grid_world_cpp_v{N}.py train --phase 5
python train_grid_world_cpp_v{N}.py train --phase 10 --from data/<modelo>.zip
```

#### Checkpoints periódicos (apenas v4)

Por padrão, a v4 salva um checkpoint **a cada 1 000 000 timesteps** durante
qualquer estágio do treino, em
`data/checkpoints/<tag>/ckpt_<step>_steps.zip`. Isso protege contra perda
de progresso em caso de crash. Para ajustar a frequência ou desabilitar:

```bash
# Checkpoint a cada 500k timesteps
python train_grid_world_cpp_v4.py curriculum --checkpoint-freq 500000

# Desabilita checkpoints
python train_grid_world_cpp_v4.py curriculum --checkpoint-freq 0
```

Para **retomar** um treino interrompido a partir do último checkpoint
salvo, use o `train` apontando `--init` para o `.zip` do checkpoint e
`--steps` para os timesteps restantes:

```bash
# Exemplo: crashou em 2M dos 4M da fase 3 (20x20). O ultimo checkpoint
# salvo seria ckpt_2000000_steps.zip. Retomar com 2M restantes:
python train_grid_world_cpp_v4.py train \
    --size 20 \
    --steps 2000000 \
    --init data/checkpoints/<tag_stage3>/ckpt_2000000_steps.zip \
    --ent-coef 0.015
```

### Avaliação

```bash
# Modo 'test' (uma fase, mesmo formato do baseline original)
python train_grid_world_cpp_v{N}.py test --size 10 --model data/<modelo>.zip

# Avaliação automática nos 3 grids com tabela markdown pronta
python evaluate_all.py --model data/<modelo>.zip --runs 5
```

### Visualização

```bash
python train_grid_world_cpp_v{N}.py run --size 10 --model data/<modelo>.zip
```

### Testes unitários

```bash
python test_environment.py
# ou
python -m unittest test_environment -v
```

### Comparação entre versões (raiz do repositório)

Dois scripts na raiz fazem comparações cruzadas entre v2/v3/v4:

#### `compare_runs.py` — métricas durante o **treino**

Lê `v{N}/log/<run>/progress.csv` e gera curvas de aprendizado.

```bash
# Roda contra todos os runs encontrados
python compare_runs.py

# Apenas o run mais recente por (versão, grid, suffix)
python compare_runs.py --latest

# Métricas customizadas e janela de smoothing
python compare_runs.py --metrics rollout/ep_rew_mean train/value_loss --smooth 20
```

Saídas em `results/`:
- `summary.csv` / `summary.md` — métricas finais por run
- `learning_<metric>.png` — curva por grid, comparando versões
- `summary_best_reward.png` — bar chart resumo

> Nota: `rollout/ep_rew_mean` só é registrado pelo SB3 quando o env é
> envolvido em `Monitor`. A v4 faz isso; v2/v3 não — então essa coluna
> aparece como `-` nesses runs. Métricas de política
> (`train/value_loss`, `train/explained_variance`, `train/entropy_loss`)
> são comparáveis em todas as versões.

#### `compare_evaluations.py` — métricas pós-**avaliação**

Cada `v{N}/evaluate_all.py` agora grava um JSON em `v{N}/results/eval_<modelo>_<ts>.json`
com os resultados detalhados (per-run + agregado por grid). O script central
agrega esses JSONs em tabelas e gráficos comparativos.

```bash
# Passo 1 — gerar avaliações por versão (cada uma cria seu eval_*.json)
cd v4 && python evaluate_all.py --model data/<modelo>.zip --runs 5 && cd ..
cd v3 && python evaluate_all.py --model data/<modelo>.zip --runs 5 && cd ..
cd v2 && python evaluate_all.py --model data/<modelo>.zip --runs 5 && cd ..

# Passo 2 — compilar tudo e gerar gráficos
python compare_evaluations.py
python compare_evaluations.py --latest    # apenas o JSON mais recente por versão
```

Saídas em `results/`:
- `eval_summary.csv` / `eval_summary.md` — tabela final por (versão, grid)
- `eval_full_coverage.png` — bar chart do **Full Coverage Rate** por (versão, grid)
- `eval_avg_coverage.png` — bar chart da cobertura média
- `eval_avg_steps.png` — steps médios por episódio
- `eval_full_rate_distribution.png` — box plot mostrando a variabilidade entre runs

Para desabilitar o salvamento JSON em uma execução pontual:

```bash
python evaluate_all.py --model data/<modelo>.zip --save none
```

### Oracle (apenas v4) -- sanity check do teto

```bash
cd v4
python oracle.py
python oracle.py --no-rejection   # compara com distribuição "legacy"
```
