#
# Avaliacao automatica de um modelo CPP-v2 nos tres tamanhos (5, 10, 20)
# e geracao de uma tabela markdown pronta para colar no relatorio.
#
# Uso:
#   python evaluate_all.py --model data/ppo_cpp_v2_phase20_<tag>.zip
#   python evaluate_all.py --model data/<modelo>.zip --episodes 200 --runs 5
#
# Aceita um unico modelo (testado nos 3 grids) ou tres modelos separados:
#   python evaluate_all.py --model5 data/ph5.zip --model10 data/ph10.zip --model20 data/ph20.zip
#

import argparse
import json
import sys
import types
from datetime import datetime
from pathlib import Path

import numpy as np
import gymnasium as gym

# Modelos v2 antigos foram treinados quando os modulos estavam em
# gym_custom_env/gymnasium_env/{grid_world_cpp_v2, cpp_feature_extractor}.
# O cloudpickle salvou referencias a esse caminho no .zip; ao carregar fora
# desse layout, da ModuleNotFoundError: gymnasium_env.
# Registramos um shim que aponta os antigos nomes para os modulos atuais
# (que ja estao em v2/). Isso precisa acontecer ANTES de qualquer PPO.load.
import grid_world_cpp_v2 as _gw_v2
import cpp_feature_extractor as _fe_v2
_fake_pkg = types.ModuleType("gymnasium_env")
_fake_pkg.grid_world_cpp_v2 = _gw_v2
_fake_pkg.cpp_feature_extractor = _fe_v2
sys.modules.setdefault("gymnasium_env", _fake_pkg)
sys.modules.setdefault("gymnasium_env.grid_world_cpp_v2", _gw_v2)
sys.modules.setdefault("gymnasium_env.cpp_feature_extractor", _fe_v2)

from stable_baselines3 import PPO

from grid_world_cpp_v2 import GridWorldCPPv2Env

VERSION = "v2"

ENV_ID = "gymnasium_env/GridWorldCPP-v2"

PHASES = {
    5:  dict(size=5,  obs_quantity=3,  max_steps=200),
    10: dict(size=10, obs_quantity=12, max_steps=400),
    20: dict(size=20, obs_quantity=48, max_steps=800),
}

LOCAL_VIEW = 7
SENSE_RADIUS = 1


def register_env():
    try:
        gym.register(id=ENV_ID, entry_point=GridWorldCPPv2Env)
    except Exception:
        pass


def evaluate(model, size, obs_q, max_steps, episodes, deterministic, base_seed):
    env = gym.make(
        ENV_ID,
        size=size,
        obs_quantity=obs_q,
        max_steps=max_steps,
        local_view=LOCAL_VIEW,
        sense_radius=SENSE_RADIUS,
        render_mode="rgb_array",
    )
    full = 0
    covs = []
    steps_list = []
    for i in range(episodes):
        obs, info = env.reset(seed=base_seed + i)
        done = False
        trunc = False
        steps = 0
        while not (done or trunc):
            a, _ = model.predict(obs, deterministic=deterministic)
            obs, _, done, trunc, info = env.step(a.item())
            steps += 1
        covs.append(info["coverage"])
        steps_list.append(steps)
        if done and not trunc:
            full += 1
    env.close()
    return dict(
        full_rate=full / episodes * 100,
        avg_cov=float(np.mean(covs)) * 100,
        std_cov=float(np.std(covs)) * 100,
        min_cov=float(np.min(covs)) * 100,
        max_cov=float(np.max(covs)) * 100,
        avg_steps=float(np.mean(steps_list)),
    )


def aggregate(runs):
    keys = ["full_rate", "avg_cov", "std_cov", "min_cov", "max_cov", "avg_steps"]
    out = {}
    for k in keys:
        vals = [r[k] for r in runs]
        out[k + "_mean"] = float(np.mean(vals))
        out[k + "_std"] = float(np.std(vals))
    out["full_rates"] = [r["full_rate"] for r in runs]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default=None,
                        help="Caminho para um unico modelo .zip (avaliado em 5/10/20)")
    parser.add_argument("--model5", type=str, default=None)
    parser.add_argument("--model10", type=str, default=None)
    parser.add_argument("--model20", type=str, default=None)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--runs", type=int, default=3,
                        help="Quantidade de execucoes independentes por grid")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--save", type=str, default="auto",
                        help="JSON de saida: 'auto' grava em results/eval_<modelo>_<ts>.json; "
                             "'none' desabilita; ou caminho explicito.")
    args = parser.parse_args()

    register_env()

    # mapeia phase -> modelo
    if args.model is not None:
        model_paths = {p: args.model for p in PHASES}
    else:
        model_paths = {}
        for p, arg in zip([5, 10, 20], [args.model5, args.model10, args.model20]):
            if arg is not None:
                model_paths[p] = arg
        if not model_paths:
            print("Use --model OU pelo menos um de --model5/--model10/--model20")
            sys.exit(1)

    # carrega modelos uma vez
    loaded = {}
    for p, path in model_paths.items():
        loaded[p] = PPO.load(path, device="cpu")
        print(f"Loaded model for phase {p}: {path}")

    results = {}
    for phase, model in loaded.items():
        cfg = PHASES[phase]
        runs = []
        print(f"\n--- Evaluating phase {phase} ({cfg['size']}x{cfg['size']}) ---")
        for r in range(args.runs):
            base_seed = 1000 + r * 10000
            res = evaluate(
                model,
                cfg["size"], cfg["obs_quantity"], cfg["max_steps"],
                args.episodes, args.deterministic, base_seed,
            )
            print(f"  run {r+1}: Full Coverage Rate {res['full_rate']:.1f}%  "
                  f"AvgCov {res['avg_cov']:.1f}% (std {res['std_cov']:.1f})  "
                  f"AvgSteps {res['avg_steps']:.1f}")
            runs.append(res)
        results[phase] = {
            "config": dict(cfg),
            "runs": runs,
            "aggregated": aggregate(runs),
        }

    print("\n\n========== RESUMO (markdown) ==========\n")
    print("| Grid  | Full Coverage Rate (mean +/- std) | Coverage media (%)         | Steps medios |")
    print("|-------|-----------------------------------|----------------------------|--------------|")
    for phase in sorted(results.keys()):
        agg = results[phase]["aggregated"]
        rates_str = "/".join(f"{x:.0f}" for x in agg["full_rates"])
        print(
            f"| {phase}x{phase} | "
            f"{agg['full_rate_mean']:.1f}% +/- {agg['full_rate_std']:.1f}% ({rates_str}) | "
            f"{agg['avg_cov_mean']:.1f}% +/- {agg['avg_cov_std']:.1f} | "
            f"{agg['avg_steps_mean']:.1f} |"
        )
    print(
        f"\nObs.: cada execucao usou {args.episodes} episodios "
        f"(deterministic={args.deterministic}); {args.runs} execucoes por grid."
    )

    # --- Salvamento em JSON para uso pelo compare_evaluations.py ---
    if args.save and args.save.lower() != "none":
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if args.model:
            model_basename = Path(args.model).stem
        else:
            first = next(iter(model_paths.values()))
            model_basename = Path(first).stem

        out_dir = Path("results")
        out_dir.mkdir(exist_ok=True, parents=True)

        if args.save.lower() == "auto":
            out_path = out_dir / f"eval_{model_basename}_{timestamp}.json"
        else:
            out_path = Path(args.save)
            out_path.parent.mkdir(exist_ok=True, parents=True)

        blob = {
            "metadata": {
                "version": VERSION,
                "timestamp": timestamp,
                "model_paths": {str(p): m for p, m in model_paths.items()},
                "episodes_per_run": args.episodes,
                "runs": args.runs,
                "deterministic": args.deterministic,
            },
            "phases": {str(p): v for p, v in results.items()},
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(blob, f, indent=2)
        print(f"\nSaved evaluation log -> {out_path}")


if __name__ == "__main__":
    main()
