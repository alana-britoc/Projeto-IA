import json

import numpy as np
import pytest
from imblearn.pipeline import Pipeline
from joblib import parallel_config
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier

from src.data.loader import FEATURES
from src.evaluation import run_experiment
from src.models.balance import BALANCES, apply_balance, signed_log1p, smote_pipeline
from src.models.registry import get_model

FIX = FEATURES.index("fix")


def _dados(n=300, taxa=0.15, seed=0):
    rng = np.random.default_rng(seed)
    X = np.abs(rng.normal(size=(n, len(FEATURES)))) * 100
    X[:, FIX] = rng.integers(0, 2, size=n)
    X[:, FEATURES.index("entrophy")] = rng.random(n)
    y = (rng.random(n) < taxa).astype(int)
    return X, y


class Espiao(ClassifierMixin, BaseEstimator):
    """Guarda o que recebeu no fit e no predict_proba."""

    chamadas = []

    def __init__(self, class_weight=None, alpha=1.0):
        self.class_weight = class_weight
        self.alpha = alpha

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.fit_X_, self.fit_y_ = np.asarray(X), np.asarray(y)
        Espiao.chamadas.append(("fit", len(y), float(np.mean(y))))
        return self

    def predict_proba(self, X):
        Espiao.chamadas.append(("predict", len(X), None))
        p = np.full(len(X), 0.5)
        return np.column_stack([1 - p, p])


@pytest.fixture
def chamadas(monkeypatch):
    monkeypatch.setattr(Espiao, "chamadas", [])
    return Espiao.chamadas


def test_sem_opcao_nao_muda_nada():
    _, model, params = get_model("lightgbm")
    m, p = apply_balance(model, params, FEATURES, None)
    assert m is model
    assert p is params


@pytest.mark.parametrize("model_name", ["lightgbm", "random_forest"])
def test_class_weight_sai_da_busca_e_fica_fixo(model_name):
    for balance, esperado in (("nenhum", None), ("class_weight", "balanced")):
        _, model, params = get_model(model_name)
        m, p = apply_balance(model, params, FEATURES, balance)
        assert m.get_params()["class_weight"] == esperado
        assert "class_weight" not in p
        assert set(p) == set(params) - {"class_weight"}


def test_smote_poe_o_modelo_no_pipeline_e_prefixa_a_busca():
    _, model, params = get_model("lightgbm", seed=3)
    m, p = apply_balance(model, params, FEATURES, "smote", seed=3)
    assert isinstance(m, Pipeline)
    assert list(m.named_steps) == ["prep", "smote", "clf"]
    assert m.named_steps["clf"].get_params()["class_weight"] is None
    assert m.named_steps["smote"].random_state == 3
    assert set(p) == {f"clf__{k}" for k in params if k != "class_weight"}


def test_opcao_invalida_ou_modelo_sem_class_weight():
    _, model, params = get_model("lightgbm")
    with pytest.raises(ValueError, match="desconhecido"):
        apply_balance(model, params, FEATURES, "undersampling")
    _, model, params = get_model("xgboost")
    with pytest.raises(ValueError, match="class_weight"):
        apply_balance(model, params, FEATURES, "smote")


def test_log_aceita_negativo_e_preserva_a_ordem():
    x = np.array([-100.0, -1.0, 0.0, 1.0, 1000.0])
    out = signed_log1p(x)
    assert out[2] == 0
    assert np.all(np.diff(out) > 0)


def test_smote_equilibra_so_o_treino_e_mantem_o_fix_binario(chamadas):
    X, y = _dados()
    pipe = smote_pipeline(Espiao(), FEATURES, seed=0).fit(X, y)
    clf = pipe.named_steps["clf"]
    # o SMOTE completa a classe minoritaria ate empatar
    assert len(clf.fit_y_) == 2 * (y == 0).sum()
    assert clf.fit_y_.mean() == 0.5
    # o fix fica no fim depois do ColumnTransformer
    assert set(np.unique(clf.fit_X_[:, -1])) <= {0.0, 1.0}
    # os exemplos reais passam iguais: log1p + padronizacao, sem sintetico no meio
    prep = pipe.named_steps["prep"].transform(X)
    assert np.allclose(clf.fit_X_[:len(y)], prep)
    # a padronizacao deixa lt e entrophy na mesma escala
    assert np.allclose(prep[:, :-1].std(0), 1)


def test_predict_proba_nao_reamostra(chamadas):
    X, y = _dados()
    pipe = smote_pipeline(Espiao(), FEATURES, seed=0).fit(X[:200], y[:200])
    prob = pipe.predict_proba(X[200:])
    assert prob.shape == (100, 2)
    assert chamadas[-1] == ("predict", 100, None)


def test_smote_e_reprodutivel_com_a_seed(chamadas):
    X, y = _dados()
    a = smote_pipeline(Espiao(), FEATURES, seed=0).fit(X, y).named_steps["clf"].fit_X_
    b = smote_pipeline(Espiao(), FEATURES, seed=0).fit(X, y).named_steps["clf"].fit_X_
    c = smote_pipeline(Espiao(), FEATURES, seed=1).fit(X, y).named_steps["clf"].fit_X_
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


@pytest.fixture
def split_desbalanceado(monkeypatch):
    X, y = _dados(n=400)

    def fake_split(project, setting, features):
        return {"X_train": X[:300], "y_train": y[:300], "X_test": X[300:], "y_test": y[300:],
                "ids_test": np.arange(100), "effort_test": np.full(100, 10.0)}

    monkeypatch.setattr(run_experiment, "load_split", fake_split)
    return X, y


def test_smote_nao_mexe_na_validacao_nem_no_teste(split_desbalanceado, chamadas, monkeypatch):
    """No run_one, todo predict_proba (folds da busca, limiar e teste) recebe so commits reais."""
    _, y = split_desbalanceado
    monkeypatch.setattr(run_experiment, "get_model",
                        lambda name, seed: (FEATURES, Espiao(),
                                            {"alpha": [1.0, 2.0], "class_weight": [None]}))
    limiares = []
    original = run_experiment.best_threshold
    monkeypatch.setattr(run_experiment, "best_threshold",
                        lambda yv, pv: limiares.append((len(yv), len(pv))) or original(yv, pv))

    # threads em vez de processos, pra busca registrar as chamadas aqui
    with parallel_config(backend="threading"):
        row = run_experiment.run_one("espiao", "qt", "WP", 0, n_iter=1, balance="smote")

    # treino 300: busca nos 240 iniciais, limiar nos 60 finais, teste 100
    assert limiares == [(60, 60)]
    assert row["n_train"] == 300
    assert row["n_test"] == 100
    fits = [c for c in chamadas if c[0] == "fit"]
    preds = [c[1] for c in chamadas if c[0] == "predict"]
    # TimeSeriesSplit(3) em 240 commits: folds de validacao com 60 commits cada
    assert preds == [60, 60, 60, 60, 100]
    # todo fit e com as classes empatadas, ou seja, com exemplos sinteticos
    assert all(media == 0.5 for _, _, media in fits)
    assert fits[-1][1] == 2 * (y[:300] == 0).sum()


@pytest.mark.parametrize("balance", BALANCES)
def test_run_one_com_cada_balanceamento(split_desbalanceado, balance):
    row = run_experiment.run_one("lightgbm", "qt", "WP", 0, n_iter=2, balance=balance)
    best = json.loads(row["best_params"])
    assert not any(k.endswith("class_weight") for k in best)
    assert all(k.startswith("clf__") for k in best) == (balance == "smote")
    assert 0 <= row["auc"] <= 1
    assert -1 <= row["mcc"] <= 1


def test_random_forest_com_smote(split_desbalanceado):
    row = run_experiment.run_one("random_forest", "qt", "WP", 0, n_iter=1, balance="smote")
    assert 0 <= row["auc"] <= 1


def test_smote_com_arvore_de_verdade_preve_os_dois_lados():
    X, y = _dados(n=600, taxa=0.1)
    X[:, FEATURES.index("la")] += y * 300
    pipe = smote_pipeline(RandomForestClassifier(n_estimators=20, random_state=0), FEATURES, 0)
    prob = pipe.fit(X[:400], y[:400]).predict_proba(X[400:])[:, 1]
    assert prob[y[400:] == 1].mean() > prob[y[400:] == 0].mean() + 0.3
