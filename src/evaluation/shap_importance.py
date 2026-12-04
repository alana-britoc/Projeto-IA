"""SHAP geral nos modelos de arvore: quanto e pra que lado cada feature mexe no risco

Uso: python -m src.evaluation.shap_importance
"""
import argparse
import warnings

import numpy as np
import pandas as pd
import shap
from scipy.stats import rankdata, spearmanr

from src.data.loader import FEATURES, PROJECTS, load_split
from src.evaluation import plots
from src.evaluation.compare import METRICS_DIR
from src.evaluation.feature_importance import best_params, fit, ranking

MODELS = ["random_forest", "hist_gradient_boosting", "lightgbm"]
SETTINGS = ["WP", "CP"]
SEED = 0
N_SAMPLE = 2000
N_PLOT = 400
OUTPUT = METRICS_DIR / "shap_features.csv"
RANKING = METRICS_DIR / "shap_ranking.csv"
PERMUTATION = METRICS_DIR / "importancia_features.csv"


def sample(n, size=N_SAMPLE, seed=SEED):
    # o random forest fica lento com o teste todo
    if n <= size:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size, replace=False))


def shap_values(model, X):
    with warnings.catch_warnings():
        # aviso de mudanca de formato no lightgbm, mas a saida ja vem como matriz
        warnings.filterwarnings("ignore", message="LightGBM binary classifier")
        sv = np.asarray(shap.TreeExplainer(model).shap_values(X))
    # o random forest devolve uma matriz por classe
    return sv[:, :, 1] if sv.ndim == 3 else sv


def _direction(x, s):
    if np.ptp(x) == 0 or np.ptp(s) == 0:
        return np.nan
    return spearmanr(x, s)[0]


def summarize(sv, X):
    # direcao > 0: valor alto da feature aumenta o risco
    return pd.DataFrame({"feature": FEATURES, "shap_abs_mean": np.abs(sv).mean(axis=0),
                         "direcao": [_direction(X[:, j], sv[:, j]) for j in range(len(FEATURES))]})


def percentiles(X):
    # cada projeto tem uma escala
    return rankdata(X, axis=0) / len(X)


def run_one(project, setting, metrics_dir=METRICS_DIR):
    d = load_split(project, setting, FEATURES)
    X = d["X_test"][sample(len(d["y_test"]))]
    out, raw = [], {}
    for model_name in MODELS:
        params = best_params(model_name, project, setting, metrics_dir=metrics_dir)
        sv = shap_values(fit(model_name, params, d["X_train"], d["y_train"]), X)
        out.append(summarize(sv, X).assign(model=model_name, project=project, setting=setting))
        raw[model_name] = sv
    cols = ["model", "project", "setting", "feature", "shap_abs_mean", "direcao"]
    return pd.concat(out, ignore_index=True)[cols], X, raw


def compare_rankings(res, perm):
    out = res.groupby(["model", "feature"], as_index=False)[["shap_abs_mean", "direcao"]].mean()
    out["posicao_shap"] = out.groupby("model")["shap_abs_mean"].rank(ascending=False).astype(int)
    perm = ranking(perm).rename(columns={"posicao": "posicao_permutacao"})
    out = out.merge(perm[["model", "feature", "posicao_permutacao"]], on=["model", "feature"],
                    how="left")
    return out.sort_values(["model", "posicao_shap"]).reset_index(drop=True)


def rank_agreement(rank):
    # spearman entre as posicoes do shap e da permutacao
    sub = rank.dropna(subset=["posicao_permutacao"])
    return {m: spearmanr(g["posicao_shap"], g["posicao_permutacao"])[0]
            for m, g in sub.groupby("model")}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--projects", nargs="+", default=PROJECTS, choices=PROJECTS)
    parser.add_argument("--settings", nargs="+", default=SETTINGS, choices=SETTINGS)
    args = parser.parse_args()

    rows, swarm = [], {m: [] for m in MODELS}
    for project in args.projects:
        for setting in args.settings:
            res, X, raw = run_one(project, setting)
            rows.append(res)
            if setting == "WP":
                pick = np.random.default_rng(SEED).permutation(len(X))[:N_PLOT]
                pct = percentiles(X)[pick]
                for model_name, sv in raw.items():
                    swarm[model_name].append((sv[pick], pct))
            print(f"{project:9} {setting} ok", flush=True)

    res = pd.concat(rows, ignore_index=True)
    res.to_csv(OUTPUT, index=False)
    rank = compare_rankings(res, pd.read_csv(PERMUTATION))
    rank.to_csv(RANKING, index=False)
    saved = [str(OUTPUT), str(RANKING)]
    if any(swarm.values()):
        order = {m: list(rank.loc[rank["model"] == m, "feature"]) for m in MODELS}
        data = {m: (np.vstack([s for s, _ in v]), np.vstack([p for _, p in v]))
                for m, v in swarm.items()}
        saved.append(str(plots.plot_shap_beeswarm(data, order)))

    print("\n" + rank.pivot(index="feature", columns="model", values="posicao_shap")
          .sort_values(MODELS[-1]).to_string())
    for model_name, rho in rank_agreement(rank).items():
        print(f"{model_name}: spearman entre o ranking do SHAP e o da permutação = {rho:.2f}")
    print("Salvo em " + ", ".join(saved))


if __name__ == "__main__":
    main()
