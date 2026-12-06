"""Avaliacao em varias janelas de tempo (#54)

Hoje cada projeto tem um so corte de teste (os 20% finais). Aqui o historico completo desde 2011
e cortado em semestres (jan-jun e jul-dez): cada semestre e um teste, e o treino e tudo o que
veio antes dele. A primeira janela comeca depois de 2 anos de historico.

Os modelos usam os hiperparametros da busca do WP (seed 0), pra nao rodar a busca em cada janela.
So entram metricas que nao dependem de limiar (AUC, PR-AUC, Popt e Recall@20%).

Uso: python -m src.evaluation.time_windows
Saida: results/metrics/janelas.csv, results/metrics/testes_janelas.csv e
       results/figures/janelas_auc.png
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.loader import FEATURES, PROJECTS, load_split, load_timeline
from src.evaluation import plots
from src.evaluation.compare import METRICS_DIR, verdict
from src.evaluation.feature_importance import best_params, fit
from src.evaluation.metrics import popt, recall_at_effort
from src.evaluation.stats import holm, paired_test
from src.models.registry import MODELS as REGISTRY

MODELS = ["lapredict", "lightgbm", "xgboost", "random_forest", "hist_gradient_boosting"]
BASELINE = "lapredict"
METRICS = ["auc", "pr_auc", "popt", "recall_20"]
WARMUP_YEARS = 2
MONTHS = 6
# janela com menos commits ou defeitos que isso fica de fora (AUC instavel)
MIN_COMMITS = 200
MIN_DEFECTS = 20
OUTPUT = METRICS_DIR / "janelas.csv"
TESTS = METRICS_DIR / "testes_janelas.csv"


def windows(dates, warmup_years=WARMUP_YEARS, months=MONTHS):
    """Semestres do calendario (inicio, fim) depois de `warmup_years` de historico.

    O ultimo pode estar incompleto; o filtro de tamanho fica no run_project.
    """
    dates = pd.DatetimeIndex(dates)
    # o inicio do historico vai pro inicio de semestre mais proximo: 03/01/2011 e 31/12/2010
    # (openstack) viram 01/01/2011, e todos os projetos ficam com as mesmas janelas
    first = dates.min()
    floor = pd.Timestamp(year=first.year, month=1 if first.month <= 6 else 7, day=1)
    ceil = floor + pd.DateOffset(months=months)
    origin = floor if first - floor <= ceil - first else ceil
    start = origin + pd.DateOffset(years=warmup_years)
    out = []
    while start <= dates.max():
        end = start + pd.DateOffset(months=months)
        out.append((start, end))
        start = end
    return out


def label(start):
    return f"{start.year}-{1 if start.month <= 6 else 2}"


def evaluate(y, prob, effort):
    return {"auc": roc_auc_score(y, prob), "pr_auc": average_precision_score(y, prob),
            "popt": popt(y, prob, effort), "recall_20": recall_at_effort(y, prob, effort)}


def run_project(project, d, models=MODELS, seed=0, metrics_dir=METRICS_DIR):
    """Uma linha por modelo x janela. `d` e o load_timeline do projeto."""
    params = {m: best_params(m, project, "WP", seed, metrics_dir) for m in models}
    rows = []
    for start, end in windows(d["dates"]):
        train = d["dates"] < np.datetime64(start)
        test = (d["dates"] >= np.datetime64(start)) & (d["dates"] < np.datetime64(end))
        y_test = d["y"][test]
        n_defects = int(y_test.sum())
        if test.sum() < MIN_COMMITS or n_defects < MIN_DEFECTS or n_defects == len(y_test):
            continue
        info = {"project": project, "janela": label(start), "inicio": start.date().isoformat(),
                "n_treino": int(train.sum()), "n_teste": int(test.sum()),
                "taxa_defeitos": float(y_test.mean()), "seed": seed}
        for model_name in models:
            cols = [FEATURES.index(f) for f in REGISTRY[model_name]["features"]]
            model = fit(model_name, params[model_name], d["X"][train][:, cols], d["y"][train],
                        seed)
            prob = model.predict_proba(d["X"][test][:, cols])[:, 1]
            row = {"model": model_name, **info, **evaluate(y_test, prob, d["effort"][test])}
            if model_name == BASELINE:
                # no openstack ate 2015, commits de dezenas de milhares de linhas sem defeito
                # deixam o coeficiente do la negativo, e o LApredict inverte a ordem
                row["coef_la"] = float(model[-1].coef_.ravel()[0])
            rows.append(row)
    return rows


def inverted(res, baseline=BASELINE):
    """Pares projeto x janela em que o coeficiente do la no LApredict saiu negativo."""
    base = res[(res["model"] == baseline) & (res["coef_la"] < 0)]
    return set(zip(base["project"], base["janela"]))


def drop_pairs(res, pairs):
    keep = [(p, j) not in pairs for p, j in zip(res["project"], res["janela"])]
    return res[keep]


def gains(res, baseline=BASELINE):
    """Diferenca de cada modelo para o baseline em cada projeto x janela."""
    keys = ["project", "janela"]
    base = res[res["model"] == baseline].set_index(keys)[METRICS]
    out = []
    for model, sub in res[res["model"] != baseline].groupby("model", sort=False):
        diff = sub.set_index(keys)[METRICS] - base.loc[sub.set_index(keys).index]
        out.append(diff.assign(model=model).reset_index())
    return pd.concat(out, ignore_index=True)


def tests(res, baseline=BASELINE):
    """Wilcoxon (com Holm entre os modelos) e Cliff's delta sobre todos os pares projeto x janela."""
    keys = ["project", "janela"]
    base = res[res["model"] == baseline].set_index(keys)
    rows = []
    for metric in METRICS:
        block = []
        for model in [m for m in dict.fromkeys(res["model"]) if m != baseline]:
            sub = res[res["model"] == model].set_index(keys)
            b = base.loc[sub.index, metric]
            r = paired_test(sub[metric].to_numpy(), b.to_numpy())
            block.append({"metric": metric, "model": model, "baseline": baseline,
                          "mean_diff": float((sub[metric] - b).mean()), **r})
        p_adj = holm([r["p_value"] for r in block])
        for r, p in zip(block, p_adj):
            r["p_holm"] = p
            r["verdict"] = verdict(r)
        rows += block
    return pd.DataFrame(rows)


def by_year(res, baseline=BASELINE, metric="auc"):
    """Ganho medio sobre o baseline por ano (media dos projetos), pra ver se muda com o tempo."""
    g = gains(res, baseline)
    g["ano"] = g["janela"].str[:4].astype(int)
    return g.pivot_table(index="model", columns="ano", values=metric, aggfunc="mean")


def wp_test_starts(projects):
    """Data do primeiro commit de teste do WP, pra marcar no grafico o periodo avaliado hoje."""
    out = {}
    for p in projects:
        n_test = len(load_split(p, "WP", ["la"])["y_test"])
        out[p] = pd.Timestamp(load_timeline(p, ["la"])["dates"][-n_test])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--projects", nargs="+", default=PROJECTS, choices=PROJECTS)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = []
    for project in args.projects:
        rows += run_project(project, load_timeline(project), seed=args.seed)
        print(f"{project:9} ok", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(OUTPUT, index=False)
    inv = inverted(res)
    t = pd.concat([tests(res).assign(pares="todos"),
                   tests(drop_pairs(res, inv)).assign(pares="sem LApredict invertido")],
                  ignore_index=True)
    t.to_csv(TESTS, index=False)

    n = res[res["model"] == BASELINE].groupby("project").size()
    print(f"\n{n.sum()} pares projeto x janela: " + ", ".join(f"{p} {k}" for p, k in n.items()))
    print(f"LApredict com coeficiente do la negativo em {len(inv)} pares: {sorted(inv)}")
    print("\nTestes contra o LApredict:")
    print(t[["pares", "metric", "model", "n", "wins", "losses", "mean_diff", "p_holm", "delta",
             "magnitude", "verdict"]].round(4).to_string(index=False))
    print("\nGanho médio de AUC sobre o LApredict por ano:")
    print(by_year(res).round(3).to_string())
    print("\nO mesmo, sem as janelas com o LApredict invertido:")
    print(by_year(drop_pairs(res, inv)).round(3).to_string())
    fig = plots.plot_time_windows(res, wp_test_starts(list(n.index)))
    print(f"\nSalvo em {OUTPUT}, {TESTS} e {fig}")


if __name__ == "__main__":
    main()
