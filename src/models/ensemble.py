"""Ensemble com soft voting entre os quatro modelos que superam o LApredict (#47)

A probabilidade e a media das probabilidades do LightGBM, XGBoost, Random Forest e
HistGradientBoosting. Cada um usa os best_params que a busca achou pra aquele projeto, cenario e
seed (results/metrics/experimentos_<modelo>.csv), entao o ensemble nao roda busca nenhuma.

Stacking ficou de fora: o StackingClassifier nao aceita o TimeSeriesSplit, e com KFold o
meta-modelo veria commits do futuro.
"""
import json

import pandas as pd
from sklearn.ensemble import VotingClassifier

from src.data.loader import ROOT
from src.models.registry import get_model

NAME = "ensemble"
MEMBERS = ["lightgbm", "xgboost", "random_forest", "hist_gradient_boosting"]
METRICS_DIR = ROOT / "results" / "metrics"


def member_params(model_name, project, setting, seed, metrics_dir=METRICS_DIR):
    """best_params da busca desse modelo nesse projeto, cenario e seed."""
    path = metrics_dir / f"experimentos_{model_name}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe: rode o run_experiment do {model_name} antes")
    df = pd.read_csv(path)
    row = df[(df["project"] == project) & (df["setting"] == setting) & (df["seed"] == seed)]
    if row.empty:
        raise ValueError(f"{model_name} sem resultado para {project} {setting} seed={seed}: "
                         "rode o run_experiment dessa combinação antes")
    return json.loads(row["best_params"].iloc[0])


def build_ensemble(project, setting, seed, metrics_dir=METRICS_DIR):
    """VotingClassifier soft com os quatro modelos ja com os hiperparametros da busca."""
    estimators = []
    for name in MEMBERS:
        features, model, _ = get_model(name, seed)
        model.set_params(**member_params(name, project, setting, seed, metrics_dir))
        estimators.append((name, model))
    # sem pesos: os quatro tem AUC parecida, e escolher pesos pediria outra validacao
    return features, VotingClassifier(estimators, voting="soft")
