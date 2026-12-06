"""Robustez do LApredict a commits gigantes (#66)

1. Roda o LApredict original e as versoes robustas (log, teto e posto do la) no dataset do
   artigo (WP, CP e CP_crono), nas janelas de seis meses da #54 e nos 13 projetos do ApacheJIT
   (#56), e conta em quantos casos o coeficiente do la sai negativo.
2. Compara cada versao com o LApredict original e com o LightGBM (resultados ja salvos), pelo
   Wilcoxon com Holm e pelo Cliff's delta.
3. Teste controlado: injeta k commits gigantes sem defeito no treino do WP de cada projeto e ve
   a partir de quantos o LApredict inverte.

As regressoes nao tem nada aleatorio, entao basta uma seed. O limiar segue o run_one (20% finais
do treino); nas janelas, como na #54, so entram as metricas que nao dependem dele.

Uso: python -m src.evaluation.lapredict_robustness
Saida: results/metrics/lapredict_robusto.csv, lapredict_robusto_testes.csv e
       lapredict_injecao.csv
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.data import apachejit
from src.data.loader import PROJECTS, SETTINGS, load_split, load_timeline
from src.evaluation import time_windows as tw
from src.evaluation.compare import METRICS_DIR, verdict
from src.evaluation.metrics import best_threshold, compute_metrics
from src.evaluation.stats import holm, paired_test
from src.models.lapredict_variants import ORIGINAL, VARIANTS, build, la_coef

NAMES = [ORIGINAL, *VARIANTS]
REFERENCE = "lightgbm"
OUTPUT = METRICS_DIR / "lapredict_robusto.csv"
TESTS = METRICS_DIR / "lapredict_robusto_testes.csv"
INJECTION = METRICS_DIR / "lapredict_injecao.csv"
# maior la do historico completo e 127 mil (openstack)
GIANT_LA = 100_000
INJECT = [0, 1, 2, 5, 10, 20, 50, 100]
TEST_METRICS = ["auc", "pr_auc"]


def evaluate(name, d, seed=0):
    """Mesmo procedimento do run_one, sem busca: limiar nos 20% finais do treino."""
    X, y = d["X_train"], d["y_train"]
    cut = int(len(y) * 0.8)
    model = build(name, seed)
    val = clone(model).fit(X[:cut], y[:cut])
    threshold = best_threshold(y[cut:], val.predict_proba(X[cut:])[:, 1])
    model.fit(X, y)
    prob = model.predict_proba(d["X_test"])[:, 1]
    return {"model": name, "coef_la": la_coef(model),
            **compute_metrics(d["y_test"], prob, threshold, effort=d["effort_test"])}


def run_paper(seed=0):
    rows = []
    for project in PROJECTS:
        for setting in SETTINGS:
            d = load_split(project, setting, ["la"])
            rows += [{"dataset": "artigo", "project": project, "par": setting,
                      **evaluate(n, d, seed)} for n in NAMES]
    return rows


def run_windows(seed=0):
    rows = []
    for project in PROJECTS:
        d = load_timeline(project, ["la"])
        for start, end in tw.windows(d["dates"]):
            train = d["dates"] < np.datetime64(start)
            test = (d["dates"] >= np.datetime64(start)) & (d["dates"] < np.datetime64(end))
            y = d["y"][test]
            if test.sum() < tw.MIN_COMMITS or y.sum() < tw.MIN_DEFECTS or y.sum() == len(y):
                continue
            for name in NAMES:
                model = build(name, seed).fit(d["X"][train], d["y"][train])
                prob = model.predict_proba(d["X"][test])[:, 1]
                rows.append({"dataset": "janelas", "project": project, "par": tw.label(start),
                             "model": name, "coef_la": la_coef(model),
                             **tw.evaluate(y, prob, d["effort"][test])})
    return rows


def run_apachejit(seed=0):
    rows = []
    for project in apachejit.projects():
        d = apachejit.load_split(project, "WP", ["la"])
        rows += [{"dataset": "apachejit", "project": project, "par": "WP",
                  **evaluate(n, d, seed)} for n in NAMES]
    return rows


def reference(metrics_dir=METRICS_DIR):
    """LightGBM ja avaliado em cada par (media das seeds), no mesmo formato."""
    paper = pd.read_csv(metrics_dir / f"experimentos_{REFERENCE}.csv")
    paper = (paper.groupby(["project", "setting"])[TEST_METRICS].mean().reset_index()
             .rename(columns={"setting": "par"}).assign(dataset="artigo"))
    win = pd.read_csv(metrics_dir / "janelas.csv")
    win = (win[win["model"] == REFERENCE].rename(columns={"janela": "par"})
           [["project", "par", *TEST_METRICS]].assign(dataset="janelas"))
    aj = pd.read_csv(metrics_dir / f"apachejit_{REFERENCE}.csv")
    aj = (aj.groupby("project")[TEST_METRICS].mean().reset_index()
          .assign(par="WP", dataset="apachejit"))
    return pd.concat([paper, win, aj], ignore_index=True).assign(model=REFERENCE)


def pairs(res, dataset):
    """Pares de cada dataset. No artigo, WP + CP, como na comparacao final (12 pares)."""
    sub = res[res["dataset"] == dataset]
    if dataset == "artigo":
        sub = sub[sub["par"].isin(["WP", "CP"])]
    return sub


def tests(res):
    """Cada versao robusta contra o LApredict original e contra o LightGBM, por dataset."""
    rows = []
    for dataset in dict.fromkeys(res["dataset"]):
        sub = pairs(res, dataset)
        wide = {m: g.set_index(["project", "par"]) for m, g in sub.groupby("model")}
        for against in (ORIGINAL, REFERENCE):
            if against not in wide:
                continue
            for metric in TEST_METRICS:
                block = []
                for name in VARIANTS:
                    a = wide[name][metric]
                    b = wide[against][metric].reindex(a.index)
                    r = paired_test(a.to_numpy(), b.to_numpy())
                    block.append({"dataset": dataset, "versao": name, "contra": against,
                                  "metric": metric, "mean_diff": float((a - b).mean()), **r})
                for r, p in zip(block, holm([r["p_value"] for r in block])):
                    r["p_holm"] = p
                    r["verdict"] = verdict(r)
                rows += block
    return pd.DataFrame(rows)


def negative_coefs(res):
    """Quantos pares tem o coeficiente do la negativo, por dataset e versao."""
    sub = res[res["model"].isin(NAMES)]
    out = sub.assign(neg=sub["coef_la"] < 0).pivot_table(
        index="model", columns="dataset", values="neg", aggfunc="sum", sort=False)
    out.loc["pares"] = sub[sub["model"] == ORIGINAL].groupby("dataset").size()
    return out.astype(int)


def inject(d, k, la=GIANT_LA):
    """Treino com k commits gigantes sem defeito no inicio (o teste nao muda)."""
    X = np.vstack([np.full((k, 1), float(la)), d["X_train"]])
    y = np.concatenate([np.zeros(k, int), d["y_train"]])
    return {**d, "X_train": X, "y_train": y}


def run_injection(ks=INJECT, seed=0):
    rows = []
    for project in PROJECTS:
        d = load_split(project, "WP", ["la"])
        for k in ks:
            dk = inject(d, k)
            for name in NAMES:
                r = evaluate(name, dk, seed)
                rows.append({"project": project, "k": k, "model": name,
                             "coef_la": r["coef_la"], "auc": r["auc"]})
    return pd.DataFrame(rows)


def first_inversion(inj):
    """Menor k que deixa o coeficiente negativo, por projeto e versao (vazio se nenhum)."""
    neg = inj[inj["coef_la"] < 0]
    return neg.groupby(["model", "project"])["k"].min().unstack("project")


def main():
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    res = pd.DataFrame(run_paper() + run_windows() + run_apachejit())
    res.to_csv(OUTPUT, index=False)
    t = tests(pd.concat([res, reference()], ignore_index=True))
    t.to_csv(TESTS, index=False)
    inj = run_injection()
    inj.to_csv(INJECTION, index=False)

    print("Pares com o coeficiente do la negativo:")
    print(negative_coefs(res).to_string())
    print("\nAUC média por dataset:")
    ref = reference()
    allres = pd.concat([pairs(res, d) for d in res["dataset"].unique()]
                       + [pairs(ref, d) for d in ref["dataset"].unique()])
    print(allres.pivot_table(index="model", columns="dataset", values="auc").round(3).to_string())
    print("\nTestes:")
    print(t[["dataset", "versao", "contra", "metric", "n", "wins", "losses", "mean_diff",
             "p_holm", "delta", "verdict"]].round(4).to_string(index=False))
    print("\nMenor número de commits gigantes que inverte o coeficiente (vazio = nenhum até "
          f"{max(INJECT)}):")
    print(first_inversion(inj).to_string())
    print(f"\nSalvo em {OUTPUT}, {TESTS} e {INJECTION}")


if __name__ == "__main__":
    main()
