"""Intervalo de confianca da diferenca de AUC para o LApredict por bootstrap (#55)

A comparacao final diz se a vantagem existe juntando os projetos (Wilcoxon), mas nao diz se ela
e real num projeto especifico. Aqui cada modelo e treinado uma vez (hiperparametros da busca,
seed 0), e o teste e sorteado com reposicao 1000 vezes. Em cada sorteio, os mesmos commits valem
pros dois modelos (bootstrap pareado), e a diferenca de AUC vai pra distribuicao. O intervalo de
95% sao os percentis 2,5 e 97,5.

Commits vizinhos se parecem (#51), entao sortear commits soltos deixa o intervalo estreito
demais. Por isso ha dois sorteios: "simples" (commits) e "semanas" (semanas inteiras de commits,
um bootstrap por blocos). O resultado principal usa o por semanas.

Uso: python -m src.evaluation.bootstrap
Saida: results/metrics/bootstrap_auc.csv e results/figures/bootstrap_auc.png
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from src.data.loader import FEATURES, PROJECTS, ROOT, SETTINGS, load_split
from src.evaluation import plots
from src.evaluation.compare import METRICS_DIR
from src.evaluation.feature_importance import best_params, fit
from src.models.registry import MODELS as REGISTRY

MODELS = ["lightgbm", "xgboost", "random_forest", "hist_gradient_boosting"]
BASELINE = "lapredict"
METHODS = ["semanas", "simples"]
N_BOOT = 1000
OUTPUT = METRICS_DIR / "bootstrap_auc.csv"
# as probabilidades no teste nao sao versionadas (data/processed e ignorado pelo git)
PROBS = ROOT / "data" / "processed" / "probabilidades_teste.csv"


def auc(y, score):
    """AUC pela soma dos postos (Mann-Whitney), igual ao roc_auc_score e bem mais rapida."""
    n_pos = y.sum()
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return np.nan
    ranks = rankdata(score)
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def week_groups(dates):
    """Indices dos commits de cada semana (segunda a domingo)."""
    weeks = pd.DatetimeIndex(dates).to_period("W-SUN")
    return [np.flatnonzero(weeks == w) for w in pd.unique(weeks)]


def resample(n, groups, method, rng):
    """Indices de um sorteio: commits soltos ou semanas inteiras, com reposicao."""
    if method == "simples":
        return rng.integers(0, n, size=n)
    if method == "semanas":
        chosen = rng.integers(0, len(groups), size=len(groups))
        return np.concatenate([groups[i] for i in chosen])
    raise ValueError(f"método desconhecido: {method}")


def paired_bootstrap(y, prob, base, dates, method, n_boot=N_BOOT, seed=0):
    """Diferenca de AUC (prob - base) em cada sorteio, com os mesmos commits pros dois."""
    rng = np.random.default_rng(seed)
    groups = week_groups(dates) if method == "semanas" else None
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = resample(len(y), groups, method, rng)
        out[b] = auc(y[idx], prob[idx]) - auc(y[idx], base[idx])
    return out


def interval(diffs, level=0.95):
    diffs = diffs[~np.isnan(diffs)]
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(diffs, [tail, 100 - tail])
    return float(lo), float(hi)


def predict(project, setting, models=(BASELINE, *MODELS), seed=0, metrics_dir=METRICS_DIR):
    """Probabilidade de cada modelo em cada commit de teste, com o rotulo e a data."""
    d = load_split(project, setting)
    out = pd.DataFrame({"project": project, "setting": setting, "_id": d["ids_test"],
                        "date": d["dates_test"], "bug": d["y_test"]})
    for model_name in models:
        cols = [FEATURES.index(f) for f in REGISTRY[model_name]["features"]]
        params = best_params(model_name, project, setting, seed, metrics_dir)
        model = fit(model_name, params, d["X_train"][:, cols], d["y_train"], seed)
        out[model_name] = model.predict_proba(d["X_test"][:, cols])[:, 1]
    return out


def run(probs, models=MODELS, methods=METHODS, n_boot=N_BOOT, seed=0):
    rows = []
    for (project, setting), sub in probs.groupby(["project", "setting"], sort=False):
        y = sub["bug"].to_numpy()
        base = sub[BASELINE].to_numpy()
        dates = sub["date"].to_numpy()
        for model in models:
            prob = sub[model].to_numpy()
            for method in methods:
                diffs = paired_bootstrap(y, prob, base, dates, method, n_boot, seed)
                lo, hi = interval(diffs)
                rows.append({"model": model, "project": project, "setting": setting,
                             "metodo": method, "diferenca": auc(y, prob) - auc(y, base),
                             "ic_inferior": lo, "ic_superior": hi,
                             "n_teste": len(y), "n_semanas": len(week_groups(dates))})
    return pd.DataFrame(rows)


def above_zero(res, method="semanas"):
    """Quantos projetos tem o intervalo todo acima de zero, por modelo e cenario."""
    sub = res[res["metodo"] == method].assign(acima=lambda d: d["ic_inferior"] > 0)
    return sub.pivot_table(index="model", columns="setting", values="acima", aggfunc="sum",
                           sort=False)


def width_ratio(res):
    """Largura do intervalo por semanas dividida pela do simples, em cada modelo x projeto."""
    w = res.assign(largura=res["ic_superior"] - res["ic_inferior"]).pivot_table(
        index=["model", "project", "setting"], columns="metodo", values="largura")
    return w["semanas"] / w["simples"]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--reuse", action="store_true",
                        help="usa as probabilidades já salvas em data/processed")
    args = parser.parse_args()

    if args.reuse and PROBS.exists():
        probs = pd.read_csv(PROBS, parse_dates=["date"])
    else:
        probs = pd.concat([predict(p, s) for p in PROJECTS for s in SETTINGS], ignore_index=True)
        PROBS.parent.mkdir(parents=True, exist_ok=True)
        probs.to_csv(PROBS, index=False)
    res = run(probs, n_boot=args.n_boot)
    res.to_csv(OUTPUT, index=False)

    print("Projetos com o intervalo (por semanas) todo acima de zero, de 6:")
    print(above_zero(res).to_string())
    print("\nO mesmo com o bootstrap simples:")
    print(above_zero(res, "simples").to_string())
    r = width_ratio(res)
    print(f"\nO intervalo por semanas é {r.median():.2f} vez a largura do simples (mediana; "
          f"de {r.min():.2f} a {r.max():.2f})")
    fig = plots.plot_bootstrap(res)
    print(f"\nSalvo em {OUTPUT} e {fig}")


if __name__ == "__main__":
    main()
