"""Compara as buscas de hiperparametros com o mesmo orcamento: aleatoria, grid, AG e PSO (#48)

Todas validam como o run_experiment: TimeSeriesSplit(3) e AUC nos 80% iniciais do treino.
O orcamento e o tamanho da grade do modelo (48 combinacoes).

Uso: python -m src.evaluation.search_comparison --seeds 0 1 2 3 4
"""
import argparse

import pandas as pd
from sklearn.model_selection import ParameterGrid

from src.data.loader import PROJECTS
from src.evaluation import plots
from src.evaluation.compare import METRICS_DIR, verdict
from src.evaluation.run_experiment import run_one, save
from src.evaluation.stats import holm, paired_test
from src.models.registry import MODELS as REGISTRY

MODELS = [m for m in REGISTRY if "grid" in REGISTRY[m]]
SEARCHES = ["random", "grid", "ga", "pso"]
SEARCH_NAMES = {"random": "aleatória", "grid": "grid", "ga": "AG", "pso": "PSO"}
SETTINGS = ["WP", "CP"]
KEYS = ["model", "project", "setting", "seed", "search"]
SUMMARY = METRICS_DIR / "resumo_buscas.csv"
TESTS = METRICS_DIR / "testes_buscas.csv"


def output_path(model_name, metrics_dir=METRICS_DIR):
    # fora do padrao experimentos_*.csv pro compare.py nao achar que e um modelo
    return metrics_dir / f"buscas_{model_name}.csv"


def budget(model_name):
    return len(ParameterGrid(REGISTRY[model_name]["grid"]))


def done(path):
    if not path.exists():
        return set()
    return set(pd.read_csv(path)[KEYS].itertuples(index=False, name=None))


def run(models, projects, settings, seeds, searches, metrics_dir=METRICS_DIR):
    for model_name in models:
        path = output_path(model_name, metrics_dir)
        skip = done(path)
        for project in projects:
            for setting in settings:
                for seed in seeds:
                    for search in searches:
                        if (model_name, project, setting, seed, search) in skip:
                            continue
                        row = run_one(model_name, project, setting, seed, budget(model_name),
                                      search)
                        save({**row, "search": search}, path, KEYS)
                        print(f"{model_name:13} {project:9} {setting} seed={seed} "
                              f"{search:6} cv={row['cv_auc']:.4f} teste={row['auc']:.4f} "
                              f"{row['tune_s']:.0f}s", flush=True)


def load(models, metrics_dir=METRICS_DIR):
    files = [output_path(m, metrics_dir) for m in models]
    files = [f for f in files if f.exists()]
    if not files:
        raise FileNotFoundError(f"nenhum buscas_*.csv em {metrics_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def summarize(res):
    out = (res.groupby(["model", "search"], sort=False)
           .agg(cv_auc=("cv_auc", "mean"), auc=("auc", "mean"), tune_s=("tune_s", "mean"))
           .reset_index())
    # media da razao em cada par, igual ao grafico
    t = res.pivot_table(index=["model", "project", "setting"], columns="search", values="tune_s")
    ratio = t.div(t["random"], axis=0).groupby(level="model").mean()
    out["tempo_vs_aleatoria"] = [ratio.at[m, s] for m, s in zip(out["model"], out["search"])]
    return out


def compare_to_random(res, metric):
    """Wilcoxon + Cliff de cada busca contra a aleatoria. Par = projeto x cenario."""
    wide = res.pivot_table(index=["model", "project", "setting"], columns="search",
                           values=metric)
    rows = []
    for model_name, g in wide.groupby(level="model"):
        for search in [s for s in SEARCHES[1:] if s in g]:
            r = paired_test(g[search].to_numpy(), g["random"].to_numpy())
            rows.append({"metric": metric, "model": model_name, "search": search, **r})
    out = pd.DataFrame(rows)
    out["p_holm"] = out.groupby("model")["p_value"].transform(holm)
    out["verdict"] = out.apply(verdict, axis=1)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--projects", nargs="+", default=PROJECTS, choices=PROJECTS)
    parser.add_argument("--settings", nargs="+", default=SETTINGS, choices=SETTINGS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--searches", nargs="+", default=SEARCHES, choices=SEARCHES)
    args = parser.parse_args()

    run(args.models, args.projects, args.settings, args.seeds, args.searches, METRICS_DIR)
    res = load(args.models, METRICS_DIR)
    summ = summarize(res)
    tests = pd.concat([compare_to_random(res, m) for m in ("cv_auc", "auc")], ignore_index=True)
    summ.to_csv(SUMMARY, index=False)
    tests.to_csv(TESTS, index=False)
    fig = plots.plot_search_comparison(res, SEARCH_NAMES)
    print("\n" + summ.to_string(index=False, float_format="%.4f"))
    print("\n" + tests[["metric", "model", "search", "median_diff", "wins", "losses", "p_holm",
                        "delta", "verdict"]].to_string(index=False, float_format="%.4f"))
    print("Salvo em " + ", ".join(str(p) for p in (SUMMARY, TESTS, fig)))


if __name__ == "__main__":
    main()
