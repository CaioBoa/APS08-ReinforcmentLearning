"""Comparacao de runs de v2, v3 e v4.

Le os progress.csv de cada subpasta em v{N}/log/, agrega por (versao, grid),
gera graficos comparativos e produz tabelas (CSV + markdown) de metricas
finais para uso em relatorio.

Uso:
    python compare_runs.py
    python compare_runs.py --output results
    python compare_runs.py --latest                  # apenas o run mais recente por (versao, grid)
    python compare_runs.py --metrics rollout/ep_rew_mean train/value_loss
    python compare_runs.py --smooth 20               # janela de smoothing (em iterations)

Saidas em ``--output`` (default ``results/``):
    - summary.csv, summary.md       : metricas finais por run
    - learning_<metric>.png         : curva por grid, comparando versoes

Nota sobre comparabilidade:
    - ``rollout/ep_rew_mean`` e ``rollout/ep_len_mean`` so sao gravados pelo
      SB3 quando o env e envolvido em ``Monitor``. Na v4 isso e feito; em
      v2/v3 nao -- por isso essas colunas aparecem como ``-`` para esses
      runs. Metricas internas da policy (``train/explained_variance``,
      ``train/value_loss``, ``train/entropy_loss``) sao comparaveis em todos
      os runs.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

# matplotlib e opcional; falha clara se faltar.
try:
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:  # pragma: no cover
    _HAS_MPL = False


ROOT = Path(__file__).resolve().parent
VERSIONS = ["v2", "v3", "v4"]

VERSION_COLORS = {
    "v2": "tab:blue",
    "v3": "tab:orange",
    "v4": "tab:green",
}

# v2/v3: ppo_cpp_v{N}_phase{size}_<tag>
_RE_PHASE = re.compile(r"^ppo_cpp_v(\d+)_phase(\d+)_(.+)$")
# v4: ppo_cpp_v{N}_{size}_{obs}_{maxsteps}_{total}_<YYYYMMDD>_<HHMMSS>(_<suffix>)?
_RE_V4 = re.compile(
    r"^ppo_cpp_v(\d+)_(\d+)_(\d+)_(\d+)_(\d+)_(\d{8}_\d{6})(?:_(.+))?$"
)


def parse_log_dir(name: str) -> dict | None:
    """Extrai metadados do nome do diretorio de log."""
    m = _RE_PHASE.match(name)
    if m:
        return {
            "version": f"v{m.group(1)}",
            "size": int(m.group(2)),
            "suffix": m.group(3),
            "obs_qty": None,
            "max_steps": None,
            "total_steps": None,
            "timestamp": "",
        }
    m = _RE_V4.match(name)
    if m:
        return {
            "version": f"v{m.group(1)}",
            "size": int(m.group(2)),
            "obs_qty": int(m.group(3)),
            "max_steps": int(m.group(4)),
            "total_steps": int(m.group(5)),
            "timestamp": m.group(6),
            "suffix": m.group(7) or "",
        }
    return None


def load_progress(log_dir: Path) -> dict | None:
    """Le progress.csv. Retorna dict[col] -> np.ndarray (NaN onde vazio/invalido)."""
    csv_path = log_dir / "progress.csv"
    if not csv_path.is_file():
        return None
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        return None

    cols: dict[str, list[float]] = {k: [] for k in rows[0].keys()}
    for row in rows:
        for k, v in row.items():
            try:
                cols[k].append(float(v) if v not in ("", None) else math.nan)
            except (ValueError, TypeError):
                cols[k].append(math.nan)

    return {k: np.asarray(v, dtype=float) for k, v in cols.items()}


def collect_runs() -> list[dict]:
    """Varre v2/log, v3/log, v4/log e devolve lista de runs com dados carregados."""
    runs = []
    for v in VERSIONS:
        log_root = ROOT / v / "log"
        if not log_root.is_dir():
            continue
        for sub in sorted(log_root.iterdir()):
            if not sub.is_dir():
                continue
            meta = parse_log_dir(sub.name)
            if meta is None:
                continue
            data = load_progress(sub)
            if data is None or len(next(iter(data.values()), [])) == 0:
                continue
            meta["data"] = data
            meta["path"] = str(sub.relative_to(ROOT))
            meta["dir_name"] = sub.name
            runs.append(meta)
    return runs


def filter_latest(runs: list[dict]) -> list[dict]:
    """Mantem apenas o run mais recente por (version, size, suffix)."""
    bucket: dict[tuple[str, int, str], dict] = {}
    for r in runs:
        key = (r["version"], r["size"], r.get("suffix", ""))
        prev = bucket.get(key)
        if prev is None or r.get("timestamp", "") > prev.get("timestamp", ""):
            bucket[key] = r
    return list(bucket.values())


def smooth(arr: np.ndarray, window: int) -> np.ndarray:
    """Rolling-mean estavel para NaN (np.nanmean) com janela window."""
    if window <= 1 or arr.size == 0:
        return arr
    out = np.empty_like(arr, dtype=float)
    for i in range(arr.size):
        lo = max(0, i - window + 1)
        chunk = arr[lo : i + 1]
        valid = chunk[~np.isnan(chunk)]
        out[i] = float(np.mean(valid)) if valid.size else math.nan
    return out


def last_valid(arr: np.ndarray) -> float | None:
    if arr is None or arr.size == 0:
        return None
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return None
    return float(valid[-1])


def best_value(arr: np.ndarray, mode: str = "max") -> float | None:
    if arr is None or arr.size == 0:
        return None
    valid = arr[~np.isnan(arr)]
    if valid.size == 0:
        return None
    return float(valid.max() if mode == "max" else valid.min())


def fmt(x: float | None, digits: int = 2) -> str:
    if x is None:
        return "-"
    return f"{x:.{digits}f}"


def summary_rows(runs: list[dict]) -> list[dict]:
    """Compila uma linha de resumo por run."""
    rows = []
    for r in sorted(runs, key=lambda x: (x["version"], x["size"], x.get("timestamp", ""))):
        d = r["data"]
        steps = d.get("time/total_timesteps", np.array([]))
        rew = d.get("rollout/ep_rew_mean", np.array([]))
        ep_len = d.get("rollout/ep_len_mean", np.array([]))
        explained = d.get("train/explained_variance", np.array([]))
        time_elapsed = d.get("time/time_elapsed", np.array([]))
        ent_loss = d.get("train/entropy_loss", np.array([]))

        rows.append({
            "version": r["version"],
            "grid": f"{r['size']}x{r['size']}",
            "suffix": r.get("suffix", ""),
            "total_timesteps": int(last_valid(steps) or 0),
            "final_ep_rew": fmt(last_valid(rew)),
            "best_ep_rew": fmt(best_value(rew, "max")),
            "final_ep_len": fmt(last_valid(ep_len)),
            "final_explained_var": fmt(last_valid(explained), 3),
            "final_entropy_loss": fmt(last_valid(ent_loss), 3),
            "time_elapsed_s": int(last_valid(time_elapsed) or 0),
            "log_path": r["path"],
        })
    return rows


def render_table(rows: list[dict]) -> str:
    if not rows:
        return "(nenhum run encontrado)\n"
    cols = list(rows[0].keys())
    widths = {c: max(len(c), max(len(str(r[c])) for r in rows)) for c in cols}
    out = []
    out.append(" | ".join(f"{c:<{widths[c]}}" for c in cols))
    out.append("-+-".join("-" * widths[c] for c in cols))
    for r in rows:
        out.append(" | ".join(f"{str(r[c]):<{widths[c]}}" for c in cols))
    return "\n".join(out) + "\n"


def save_csv(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def save_markdown(rows: list[dict], path: Path) -> None:
    if not rows:
        return
    cols = list(rows[0].keys())
    with open(path, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(cols) + " |\n")
        f.write("|" + "|".join("-" * (len(c) + 2) for c in cols) + "|\n")
        for r in rows:
            f.write("| " + " | ".join(str(r[c]) for c in cols) + " |\n")


def plot_metric(runs: list[dict], metric: str, output: Path,
                smooth_window: int = 1) -> Path | None:
    """Grafico do metrico por (version, grid). Um subplot por size."""
    if not _HAS_MPL:
        print("[warn] matplotlib nao instalado; pulando plots")
        return None

    by_size: dict[int, list[dict]] = defaultdict(list)
    for r in runs:
        d = r["data"]
        if metric in d and "time/total_timesteps" in d:
            by_size[r["size"]].append(r)

    sizes = sorted(by_size.keys())
    if not sizes:
        print(f"[warn] metric {metric} ausente em todos os runs")
        return None

    fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 4),
                             sharey=True)
    if len(sizes) == 1:
        axes = [axes]

    for ax, size in zip(axes, sizes):
        for r in sorted(by_size[size], key=lambda x: (x["version"], x.get("timestamp", ""))):
            d = r["data"]
            x = d["time/total_timesteps"]
            y = d[metric]
            mask = ~(np.isnan(x) | np.isnan(y))
            x = x[mask]
            y = y[mask]
            if x.size == 0:
                continue
            label = f"{r['version']}"
            if r.get("suffix"):
                label += f" {r['suffix']}"
            color = VERSION_COLORS.get(r["version"], "gray")
            ax.plot(x, y, label=label, color=color,
                    alpha=0.25 if smooth_window > 1 else 0.85, linewidth=1)
            if smooth_window > 1:
                ax.plot(x, smooth(y, smooth_window), color=color,
                        alpha=0.95, linewidth=2)
        ax.set_title(f"Grid {size}x{size}")
        ax.set_xlabel("timesteps")
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[1]:
            ax.legend(fontsize=8, loc="best")

    axes[0].set_ylabel(metric)
    plt.suptitle(metric, fontsize=12)
    plt.tight_layout()

    fname = metric.replace("/", "_") + ".png"
    out_path = output / f"learning_{fname}"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    return out_path


def plot_version_summary_bar(rows: list[dict], output: Path) -> Path | None:
    """Bar chart resumo: best_ep_rew por (version, grid)."""
    if not _HAS_MPL or not rows:
        return None

    grids = sorted({r["grid"] for r in rows})
    versions = sorted({r["version"] for r in rows})
    width = 0.8 / max(1, len(versions))

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(grids))
    for i, v in enumerate(versions):
        vals = []
        for g in grids:
            matching = [r for r in rows if r["version"] == v and r["grid"] == g]
            if not matching:
                vals.append(np.nan)
                continue
            # pega o MAIOR best_ep_rew entre runs duplicados
            try:
                vals.append(max(float(r["best_ep_rew"]) for r in matching
                                if r["best_ep_rew"] != "-"))
            except ValueError:
                vals.append(np.nan)
        ax.bar(x + i * width - 0.4 + width / 2, vals, width=width,
               label=v, color=VERSION_COLORS.get(v, "gray"))

    ax.set_xticks(x)
    ax.set_xticklabels(grids)
    ax.set_ylabel("best ep_rew_mean (treino)")
    ax.set_title("Melhor recompensa media por episodio (durante treino)")
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    out_path = output / "summary_best_reward.png"
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "results",
                        help="Diretorio de saida (default: results/)")
    parser.add_argument("--latest", action="store_true",
                        help="Mantem apenas o run mais recente por (version, size, suffix)")
    parser.add_argument("--metrics", nargs="+", default=[
        "rollout/ep_rew_mean",
        "rollout/ep_len_mean",
        "train/explained_variance",
        "train/value_loss",
        "train/entropy_loss",
    ], help="Metricas a plotar")
    parser.add_argument("--smooth", type=int, default=10,
                        help="Janela de smoothing (rolling mean) das curvas (default 10)")
    args = parser.parse_args()

    args.output.mkdir(exist_ok=True, parents=True)

    runs = collect_runs()
    if not runs:
        print(f"Nenhum run encontrado em {VERSIONS} (procurei <ver>/log/*).")
        return

    if args.latest:
        runs = filter_latest(runs)

    print(f"Encontrados {len(runs)} runs:")
    for r in runs:
        suffix = f" {r['suffix']}" if r.get("suffix") else ""
        print(f"  {r['version']} grid={r['size']}x{r['size']}{suffix} "
              f"-> {r['path']}")

    rows = summary_rows(runs)
    print()
    print(render_table(rows))

    save_csv(rows, args.output / "summary.csv")
    save_markdown(rows, args.output / "summary.md")
    print(f"Saved: {args.output / 'summary.csv'}")
    print(f"Saved: {args.output / 'summary.md'}")

    for metric in args.metrics:
        out = plot_metric(runs, metric, args.output, smooth_window=args.smooth)
        if out:
            print(f"Saved: {out}")

    bar = plot_version_summary_bar(rows, args.output)
    if bar:
        print(f"Saved: {bar}")

    print(f"\nResumo escrito em {args.output}/")


if __name__ == "__main__":
    main()
