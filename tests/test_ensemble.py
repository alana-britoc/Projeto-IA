import json

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import VotingClassifier

from src.data.loader import FEATURES
from src.models import ensemble

PARAMS = {"lightgbm": {"n_estimators": 30, "num_leaves": 15, "class_weight": None},
          "xgboost": {"n_estimators": 30, "max_depth": 3, "scale_pos_weight": 2},
          "random_forest": {"n_estimators": 20, "min_samples_leaf": 5},
          "hist_gradient_boosting": {"max_iter": 30, "class_weight": "balanced"}}


def _escreve_experimentos(pasta, params=PARAMS, seeds=(0,)):
    for model, p in params.items():
        rows = [{"model": model, "project": "qt", "setting": s, "seed": seed,
                 "best_params": json.dumps(p if s == "WP" else {})}
                for s in ("WP", "CP") for seed in seeds]
        pd.DataFrame(rows).to_csv(pasta / f"experimentos_{model}.csv", index=False)


@pytest.fixture
def metrics_dir(tmp_path):
    _escreve_experimentos(tmp_path)
    return tmp_path


def test_member_params_le_a_combinacao_certa(metrics_dir):
    assert ensemble.member_params("xgboost", "qt", "WP", 0, metrics_dir) == PARAMS["xgboost"]
    assert ensemble.member_params("xgboost", "qt", "CP", 0, metrics_dir) == {}


def test_member_params_sem_a_combinacao_da_erro(metrics_dir):
    with pytest.raises(ValueError, match="go WP seed=0"):
        ensemble.member_params("lightgbm", "go", "WP", 0, metrics_dir)
    with pytest.raises(ValueError, match="seed=3"):
        ensemble.member_params("lightgbm", "qt", "WP", 3, metrics_dir)


def test_member_params_sem_o_csv_da_erro(tmp_path):
    with pytest.raises(FileNotFoundError, match="experimentos_lightgbm"):
        ensemble.member_params("lightgbm", "qt", "WP", 0, tmp_path)


def test_ensemble_usa_os_quatro_modelos_com_os_params_da_busca(metrics_dir):
    features, model = ensemble.build_ensemble("qt", "WP", 0, metrics_dir)
    assert features == FEATURES
    assert isinstance(model, VotingClassifier)
    assert model.voting == "soft"
    assert [n for n, _ in model.estimators] == ensemble.MEMBERS
    membros = dict(model.estimators)
    for name, params in PARAMS.items():
        got = membros[name].get_params()
        assert {k: got[k] for k in params} == params


def test_ensemble_repassa_a_seed(metrics_dir):
    _, model = ensemble.build_ensemble("qt", "WP", 0, metrics_dir)
    assert all(m.get_params()["random_state"] == 0 for _, m in model.estimators)


def test_probabilidade_e_a_media_dos_quatro(metrics_dir):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, len(FEATURES)))
    y = (X[:, 0] + rng.normal(size=300) > 0).astype(int)
    _, model = ensemble.build_ensemble("qt", "WP", 0, metrics_dir)
    model.fit(X[:250], y[:250])
    media = np.mean([m.predict_proba(X[250:])[:, 1] for m in model.estimators_], axis=0)
    np.testing.assert_allclose(model.predict_proba(X[250:])[:, 1], media)
