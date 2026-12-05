"""Compara nenhum tratamento, class_weight e SMOTE no LightGBM e no Random Forest (#49)

Cada rodada e um run_one com o balanceamento fixo: mesma busca (20 combinacoes), mesma
validacao do limiar (20% finais do treino) e mesmo teste do run_experiment.

Uso: python -m src.evaluation.balance_comparison --seeds 0 1 2 3 4
"""
import pandas as pd

from src.evaluation.compare import METRICS_DIR, verdict
from src.evaluation.metrics import METRIC_NAMES
from src.evaluation.run_experiment import run_one, save
from src.evaluation.stats import holm, paired_test
from src.models.balance import BALANCES

MODELS = ["lightgbm", "random_forest"]
SETTINGS = ["WP", "CP"]
METRICS = list(METRIC_NAMES)
# commits com defeito: gerrit 11,9%, qt 15%, openstack 26%, platform 36,8%, go 42,8%, jdt 48,9%
GROUPS = {"desbalanceados": ["gerrit", "qt", "openstack", "platform"],
          "equilibrados": ["go", "jdt"]}
KEYS = ["model", "project", "setting", "seed", "balance"]


def output_path(model_name, metrics_dir=METRICS_DIR):
    # fora do padrao experimentos_*.csv pro compare.py nao achar que e um modelo
    return metrics_dir / f"balanceamento_{model_name}.csv"


def done(path):
    if not path.exists():
        return set()
    return set(pd.read_csv(path)[KEYS].itertuples(index=False, name=None))


def run(models, projects, settings, seeds, balances, n_iter=20, metrics_dir=METRICS_DIR):
    for model_name in models:
        path = output_path(model_name, metrics_dir)
        skip = done(path)
        for project in projects:
            for setting in settings:
                for seed in seeds:
                    for balance in balances:
                        if (model_name, project, setting, seed, balance) in skip:
                            continue
                        row = run_one(model_name, project, setting, seed, n_iter,
                                      balance=balance)
                        save({**row, "balance": balance}, path, KEYS)
                        print(f"{model_name:13} {project:9} {setting} seed={seed} "
                              f"{balance:12} AUC={row['auc']:.4f} F1={row['f1']:.4f} "
                              f"MCC={row['mcc']:.4f}", flush=True)


def load(models, metrics_dir=METRICS_DIR):
    files = [output_path(m, metrics_dir) for m in models]
    files = [f for f in files if f.exists()]
    if not files:
        raise FileNotFoundError(f"nenhum balanceamento_*.csv em {metrics_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def group_of(project):
    return next(g for g, projects in GROUPS.items() if project in projects)


def pair_means(res):
    # media das seeds em cada par projeto x cenario
    out = res.groupby(["model", "balance", "project", "setting"], sort=False)[METRICS].mean()
    out = out.reset_index()
    out["grupo"] = out["project"].map(group_of)
    return out


def summarize(res):
    """Media de cada metrica por modelo, balanceamento e grupo de projetos."""
    pairs = pair_means(res)
    out = pd.concat([pairs, pairs.assign(grupo="todos")])
    out = out.groupby(["model", "grupo", "balance"])[METRICS].mean().reset_index()
    order = {"grupo": list(GROUPS) + ["todos"], "balance": BALANCES, "model": MODELS}
    for col, values in order.items():
        out[col] = pd.Categorical(out[col], [v for v in values if v in set(out[col])])
    return out.sort_values(["model", "grupo", "balance"]).reset_index(drop=True)


def compare_to_none(res, metric, groups=("todos", "desbalanceados")):
    """Wilcoxon + Cliff do class_weight e do SMOTE contra nenhum tratamento.

    Todos = 12 pares, desbalanceados = 8. Os equilibrados tem so 4 pares, e com 4 o Wilcoxon
    nunca chega a p < 0,05, entao nao sao testados sozinhos.
    """
    pairs = pair_means(res)
    rows = []
    for grupo in groups:
        sub = pairs if grupo == "todos" else pairs[pairs["grupo"] == grupo]
        wide = sub.pivot_table(index=["model", "project", "setting"], columns="balance",
                               values=metric)
        for model_name, g in wide.groupby(level="model", sort=False):
            for balance in [b for b in BALANCES[1:] if b in g]:
                r = paired_test(g[balance].to_numpy(), g["nenhum"].to_numpy())
                rows.append({"metric": metric, "grupo": grupo, "model": model_name,
                             "balance": balance, **r})
    out = pd.DataFrame(rows)
    out["p_holm"] = out.groupby(["grupo", "model"])["p_value"].transform(holm)
    out["verdict"] = out.apply(verdict, axis=1)
    return out