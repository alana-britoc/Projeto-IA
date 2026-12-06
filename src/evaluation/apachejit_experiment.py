"""Generalizacao no ApacheJIT (#56): as arvores tambem superam o LApredict em outros projetos?

Mesmo procedimento da grade principal (run_one): busca aleatoria com 20 combinacoes, limiar nos
20% finais do treino e as mesmas metricas, com as seeds 0 a 4. So o cenario WP, com os 80% mais
antigos de cada projeto no treino. E um experimento a parte: os 13 projetos do ApacheJIT nao se
misturam com os 12 pares do dataset do artigo.

Uso: python -m src.evaluation.apachejit_experiment --seeds 0 1 2 3 4
Saida: results/metrics/apachejit_<modelo>.csv, apachejit_resumo.csv e apachejit_testes.csv
"""
import argparse

import pandas as pd

from src.data import apachejit
from src.evaluation.compare import METRICS_DIR, verdict
from src.evaluation.metrics import METRIC_NAMES
from src.evaluation.run_experiment import run_one, save
from src.evaluation.stats import holm, paired_test

MODELS = ["lapredict", "lightgbm", "xgboost", "random_forest", "hist_gradient_boosting"]
BASELINE = "lapredict"
METRICS = list(METRIC_NAMES)
KEYS = ["model", "project", "setting", "seed"]
SUMMARY = METRICS_DIR / "apachejit_resumo.csv"
TESTS = METRICS_DIR / "apachejit_testes.csv"


def output_path(model_name, metrics_dir=METRICS_DIR):
    # fora do padrao experimentos_*.csv pro compare.py nao misturar com o dataset do artigo
    return metrics_dir / f"apachejit_{model_name}.csv"


def done(path):
    if not path.exists():
        return set()
    return set(pd.read_csv(path)[KEYS].itertuples(index=False, name=None))


def run(models, projects, seeds, n_iter=20, metrics_dir=METRICS_DIR, split=apachejit.load_split):
    for model_name in models:
        path = output_path(model_name, metrics_dir)
        skip = done(path)
        for project in projects:
            for seed in seeds:
                if (model_name, project, "WP", seed) in skip:
                    continue
                row = run_one(model_name, project, "WP", seed, n_iter, split=split,
                              available=apachejit.FEATURES_APACHE)
                save(row, path, KEYS)
                print(f"{model_name:22} {project:10} seed={seed} AUC={row['auc']:.4f} "
                      f"F1={row['f1']:.4f} MCC={row['mcc']:.4f}", flush=True)


def load(models=MODELS, metrics_dir=METRICS_DIR):
    files = [output_path(m, metrics_dir) for m in models]
    files = [f for f in files if f.exists()]
    if not files:
        raise FileNotFoundError(f"nenhum apachejit_*.csv em {metrics_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def project_means(res):
    # media das seeds em cada projeto
    return res.groupby(["model", "project"], sort=False)[METRICS].mean().reset_index()


def summarize(res):
    """Media dos projetos por modelo, e quantos projetos cada modelo ganha do LApredict na AUC."""
    pm = project_means(res)
    out = pm.groupby("model", sort=False)[METRICS].mean()
    base = pm[pm["model"] == BASELINE].set_index("project")["auc"]
    out["projetos_acima_auc"] = [
        int((pm[pm["model"] == m].set_index("project")["auc"] > base).sum()) for m in out.index]
    return out.sort_values("auc", ascending=False)


def tests(res, baseline=BASELINE):
    """Wilcoxon com Holm (entre os modelos) e Cliff's delta, com os projetos como pares."""
    pm = project_means(res)
    base = pm[pm["model"] == baseline].set_index("project")
    rows = []
    for metric in METRICS:
        block = []
        for model in [m for m in dict.fromkeys(pm["model"]) if m != baseline]:
            sub = pm[pm["model"] == model].set_index("project")
            b = base.loc[sub.index, metric]
            r = paired_test(sub[metric].to_numpy(), b.to_numpy())
            block.append({"metric": metric, "model": model, "baseline": baseline,
                          "mean_diff": float((sub[metric] - b).mean()), **r})
        for r, p in zip(block, holm([r["p_value"] for r in block])):
            r["p_holm"] = p
            r["verdict"] = verdict(r)
        rows += block
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--projects", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-iter", type=int, default=20)
    args = parser.parse_args()

    run(args.models, args.projects or apachejit.projects(), args.seeds, args.n_iter)
    res = load(args.models)
    summ = summarize(res)
    summ.to_csv(SUMMARY)
    t = tests(res)
    t.to_csv(TESTS, index=False)
    print("\nMédia dos 13 projetos:")
    print(summ.round(3).to_string())
    print("\nTestes contra o LApredict (pares = projetos):")
    print(t[["metric", "model", "n", "wins", "losses", "mean_diff", "p_holm", "delta",
             "magnitude", "verdict"]].round(4).to_string(index=False))
    print(f"\nSalvo em {SUMMARY} e {TESTS}")


if __name__ == "__main__":
    main()
