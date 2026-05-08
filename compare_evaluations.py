"""Comparacao de avaliacoes entre v2, v3 e v4.

Le os JSONs gravados por cada ``v{N}/evaluate_all.py`` (em
``v{N}/results/eval_*.json``) e produz, em ``results/``:

  - ``eval_summary.csv`` / ``eval_summary.md`` -- tabela final por (versao, grid)
  - ``eval_full_coverage.png``                 -- bar chart Full Coverage Rate
  - ``eval_avg_coverage.png``                  -- bar chart Average Coverage
  - ``eval_avg_steps.png``                     -- bar chart steps medios
  - ``eval_full_rate_distribution.png``        -- box plot da distribuicao das runs

Uso:
    python compare_evaluations.py
    python compare_evaluations.py --output results
    python compare_evaluations.py --latest      # so o JSON mais recente por (versao, grid)
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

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


def collect_eval_jsons() -> list[dict]:
    """Carrega cada eval_*.json de v{N}/results/. Retorna lista de blobs."""
    out = []
    for v in VERSIONS:
        results_dir = ROOT / v / "results"
        if not results_dir.is_dir():
            continue
        for path in sorted(results_dir.glob("eval_*.json")):
            try:
                with open(path, encoding="utf-8") as f:
                    blob = json.load(f)
            except (OSError, json.JSONDecodeError) as e:
                print(f"[warn] falha ao ler {path}: {e}")
                continue
            blob["_path"] = str(path.relative_to(ROOT))
            blob["_version_dir"] = v
            out.append(blob)
    return out


def filter_latest(blobs: list[dict]) -> list[dict]:
    """Mantem apenas o JSON mais recente por versao."""
    bucket: dict[str, dict] = {}
    for b in blobs:
        v = b.get("metadata", {}).get("version", b.get("_version_dir", "?"))
        ts = b.get("metadata", {}).get("timestamp", "")
        prev = bucket.get(v)
        if prev is None or ts > prev.get("metadata", {}).get("timestamp", ""):
            bucket[v] = b
    return list(bucket.values())


def summary_rows(blobs: list[dict]) -> list[dict]:
    """Linha de resumo por (eval_json, fase). Usa o agregado de cada fase."""
    rows = []
    for b in blobs:
        meta = b.get("metadata", {})
        v = meta.get("version", b.get("_version_dir", "?"))
        for phase_str, phase_data in sorted(b.get("phases", {}).items(),
                                            key=lambda kv: int(kv[0])):
            agg = phase_data.get("aggregated", {})
            cfg = phase_data.get("config", {})
            rows.append({
                "version": v,
                "grid": f"{cfg.get('size', phase_str)}x{cfg.get('size', phase_str)}",
                "obs_quantity": cfg.get("obs_quantity", ""),
                "max_steps": cfg.get("max_steps", ""),
                "full_rate_mean": round(agg.get("full_rate_mean", float("nan")), 2),
                "full_rate_std":  round(agg.get("full_rate_std", float("nan")), 2),
                "avg_cov_mean":   round(agg.get("avg_cov_mean", float("nan")), 2),
                "avg_cov_std":    round(agg.get("avg_cov_std", float("nan")), 2),
                "avg_steps_mean": round(agg.get("avg_steps_mean", float("nan")), 1),
                "min_cov_mean":   round(agg.get("min_cov_mean", float("nan")), 2),
                "max_cov_mean":   round(agg.get("max_cov_mean", float("nan")), 2),
                "episodes": meta.get("episodes_per_run", ""),
                "runs": meta.get("runs", ""),
                "json": b.get("_path", ""),
            })
    return rows


def render_table(rows: list[dict]) -> str:
    if not rows:
        return "(nenhuma avaliacao encontrada)\n"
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
    with open(path, "w", newline="", encoding="utf-8") as f:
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


def _grouped_means_stds(blobs, key_mean: str, key_std: str):
    """Para um dado par de chaves (mean, std), agrega por (version, grid).

    Retorna (versions, grids, means[v][g], stds[v][g]).
    """
    means: dict[str, dict[str, float]] = defaultdict(dict)
    stds: dict[str, dict[str, float]] = defaultdict(dict)
    grids_seen: set[str] = set()
    versions_seen: set[str] = set()

    for b in blobs:
        v = b.get("metadata", {}).get("version", "?")
        versions_seen.add(v)
        for phase_str, phase_data in b.get("phases", {}).items():
            cfg = phase_data.get("config", {})
            size = cfg.get("size", int(phase_str))
            grid = f"{size}x{size}"
            grids_seen.add(grid)
            agg = phase_data.get("aggregated", {})
            # se houver duplicatas, mantem o ultimo (poderia agregar, mas
            # com --latest isso nao acontece)
            means[v][grid] = float(agg.get(key_mean, float("nan")))
            stds[v][grid] = float(agg.get(key_std, float("nan")))

    versions = sorted(versions_seen)
    grids = sorted(grids_seen, key=lambda g: int(g.split("x")[0]))
    return versions, grids, means, stds


def plot_grouped_bar(blobs, key_mean, key_std, ylabel, title, out_path: Path):
    if not _HAS_MPL:
        return None
    versions, grids, means, stds = _grouped_means_stds(blobs, key_mean, key_std)
    if not versions or not grids:
        return None

    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(grids))
    width = 0.8 / max(1, len(versions))

    for i, v in enumerate(versions):
        m_vals = [means.get(v, {}).get(g, np.nan) for g in grids]
        s_vals = [stds.get(v, {}).get(g, np.nan) for g in grids]
        offset = i * width - 0.4 + width / 2
        ax.bar(x + offset, m_vals, width=width,
               yerr=s_vals, capsize=4,
               color=VERSION_COLORS.get(v, "gray"),
               label=v, edgecolor="black", linewidth=0.5)

    ax.set_xticks(x)
    ax.set_xticklabels(grids)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    return out_path


def plot_full_rate_distribution(blobs, out_path: Path):
    """Box plot das full_rates de cada run, por (version, grid)."""
    if not _HAS_MPL:
        return None

    by_vg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    grids_seen: set[str] = set()
    versions_seen: set[str] = set()

    for b in blobs:
        v = b.get("metadata", {}).get("version", "?")
        versions_seen.add(v)
        for phase_str, phase_data in b.get("phases", {}).items():
            cfg = phase_data.get("config", {})
            size = cfg.get("size", int(phase_str))
            grid = f"{size}x{size}"
            grids_seen.add(grid)
            full_rates = [r["full_rate"] for r in phase_data.get("runs", [])
                          if "full_rate" in r]
            by_vg[v][grid].extend(full_rates)

    versions = sorted(versions_seen)
    grids = sorted(grids_seen, key=lambda g: int(g.split("x")[0]))
    if not versions or not grids:
        return None

    fig, ax = plt.subplots(figsize=(max(6, 2 * len(grids) * len(versions)), 4))
    positions = []
    labels_at = []
    width = 0.8 / max(1, len(versions))
    box_data = []
    box_colors = []

    for gi, g in enumerate(grids):
        for vi, v in enumerate(versions):
            data = by_vg[v].get(g, [])
            if not data:
                continue
            pos = gi + (vi - (len(versions) - 1) / 2) * width
            positions.append(pos)
            box_data.append(data)
            box_colors.append(VERSION_COLORS.get(v, "gray"))
        labels_at.append(gi)

    if not box_data:
        plt.close()
        return None

    bp = ax.boxplot(box_data, positions=positions, widths=width * 0.9,
                    patch_artist=True)
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.set_xticks(labels_at)
    ax.set_xticklabels(grids)
    ax.set_ylabel("Full Coverage Rate (%) por run")
    ax.set_title("Distribuicao do Full Coverage Rate entre runs")
    # legenda manual
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=VERSION_COLORS.get(v, "gray"), alpha=0.7, label=v)
               for v in versions]
    ax.legend(handles=handles)
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", type=Path, default=ROOT / "results",
                        help="Diretorio de saida (default: results/)")
    parser.add_argument("--latest", action="store_true",
                        help="Mantem apenas o JSON mais recente por versao")
    args = parser.parse_args()

    args.output.mkdir(exist_ok=True, parents=True)

    blobs = collect_eval_jsons()
    if not blobs:
        print("Nenhum eval JSON encontrado em v{2,3,4}/results/eval_*.json.")
        print("Rode primeiro: cd v{N} && python evaluate_all.py --model data/<modelo>.zip")
        return

    if args.latest:
        blobs = filter_latest(blobs)

    print(f"Encontradas {len(blobs)} avaliacoes:")
    for b in blobs:
        meta = b.get("metadata", {})
        n_phases = len(b.get("phases", {}))
        print(f"  {meta.get('version', '?')} ts={meta.get('timestamp', '?')} "
              f"phases={n_phases} ({b['_path']})")

    rows = summary_rows(blobs)
    print()
    print(render_table(rows))

    save_csv(rows, args.output / "eval_summary.csv")
    save_markdown(rows, args.output / "eval_summary.md")
    print(f"Saved: {args.output / 'eval_summary.csv'}")
    print(f"Saved: {args.output / 'eval_summary.md'}")

    plots = [
        ("full_rate_mean", "full_rate_std", "Full Coverage Rate (%)",
         "Full Coverage Rate por versao e grid", "eval_full_coverage.png"),
        ("avg_cov_mean", "avg_cov_std", "Average Coverage (%)",
         "Cobertura media por versao e grid", "eval_avg_coverage.png"),
        ("avg_steps_mean", "avg_steps_std", "Steps medios por episodio",
         "Steps medios por versao e grid", "eval_avg_steps.png"),
    ]
    for key_mean, key_std, ylabel, title, fname in plots:
        out = plot_grouped_bar(blobs, key_mean, key_std, ylabel, title,
                               args.output / fname)
        if out:
            print(f"Saved: {out}")

    box_out = plot_full_rate_distribution(blobs,
                                          args.output / "eval_full_rate_distribution.png")
    if box_out:
        print(f"Saved: {box_out}")

    print(f"\nResumo de avaliacao escrito em {args.output}/")


if __name__ == "__main__":
    main()
