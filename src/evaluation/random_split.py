"""Compara a divisao cronologica do artigo com uma divisao aleatoria, no WP

Uso: python -m src.evaluation.random_split
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.data.loader import FEATURES, PROJECTS, RAW, _clean
from src.evaluation import plots
from src.evaluation.compare import METRICS_DIR
from src.evaluation.feature_importance import best_params, fit
from src.models.registry import MODELS as REGISTRY

MODELS = ["lapredict", "lightgbm"]
SEEDS = [0, 1, 2, 3, 4]
SPLITS = ["cronologica", "aleatoria"]
TRAIN_FRAC = 0.8
OUTPUT = METRICS_DIR / "divisao_aleatoria.csv"


def load_project(project):
    X, y, _ = _clean(pd.read_csv(RAW / project / f"{project}_k_feature.csv"), FEATURES)
    return X, y


def split_idx(n, split, seed):
    cut = int(n * TRAIN_FRAC)
    idx = np.arange(n) if split == "cronologica" else np.random.default_rng(seed).permutation(n)
    return idx[:cut], idx[cut:]


def run_one(model_name, project, seed, X, y, metrics_dir=METRICS_DIR):
    # mesmos hiperparametros nas duas divisoes, so muda quem cai no teste
    cols = [FEATURES.index(f) for f in REGISTRY[model_name]["features"]]
    params = best_params(model_name, project, "WP", seed, metrics_dir)
    rows = []
    for split in SPLITS:
        tr, te = split_idx(len(y), split, seed)
        model = fit(model_name, params, X[tr][:, cols], y[tr], seed)
        prob = model.predict_proba(X[te][:, cols])[:, 1]
        rows.append({"model": model_name, "project": project, "seed": seed, "divisao": split,
                     "auc": roc_auc_score(y[te], prob),
                     "defeitos_treino": y[tr].mean(), "defeitos_teste": y[te].mean()})
    return rows


def summary(res):
    out = res.groupby(["model", "project", "divisao"])["auc"].mean().unstack("divisao")[SPLITS]
    out["inflacao"] = out["aleatoria"] - out["cronologica"]
    return out.reset_index()


def model_gap(res, model="lightgbm", baseline="lapredict"):
    # vantagem media do modelo sobre o baseline em cada divisao
    mean = res.groupby(["divisao", "model"])["auc"].mean().unstack("model")
    return (mean[model] - mean[baseline]).reindex(SPLITS)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--projects", nargs="+", default=PROJECTS, choices=PROJECTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = parser.parse_args()

    rows = []
    for project in args.projects:
        X, y = load_project(project)
        for model_name in MODELS:
            for seed in args.seeds:
                rows += run_one(model_name, project, seed, X, y)
        print(f"{project:9} ok", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(OUTPUT, index=False)
    fig = plots.plot_random_split(res)

    print("\n" + summary(res).round(3).to_string(index=False))
    gap = model_gap(res)
    print(f"\nVantagem do lightgbm sobre o lapredict: cronológica {gap['cronologica']:+.3f}, "
          f"aleatória {gap['aleatoria']:+.3f}")
    print(f"Salvo em {OUTPUT} e {fig}")


if __name__ == "__main__":
    main()
