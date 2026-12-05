"""Compara nenhum tratamento, class_weight e SMOTE no LightGBM e no Random Forest (#49)

Cada rodada e um run_one com o balanceamento fixo: mesma busca (20 combinacoes), mesma
validacao do limiar (20% finais do treino) e mesmo teste do run_experiment.

Uso: python -m src.evaluation.balance_comparison --seeds 0 1 2 3 4
"""
import pandas as pd

from src.evaluation.compare import METRICS_DIR
from src.evaluation.run_experiment import run_one, save

MODELS = ["lightgbm", "random_forest"]
SETTINGS = ["WP", "CP"]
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