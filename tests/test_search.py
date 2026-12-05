import numpy as np
import pytest
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit, cross_val_score

from src.models import search

SPACE = {"n": randint(100, 501), "lr": loguniform(1e-2, 3e-1), "frac": uniform(0.5, 0.5),
         "peso": [None, "balanced"]}


def test_decode_respeita_os_limites():
    assert search.decode(SPACE, [0, 0, 0, 0]) == {"n": 100, "lr": pytest.approx(0.01),
                                                  "frac": 0.5, "peso": None}
    assert search.decode(SPACE, [1, 1, 1, 1]) == {"n": 500, "lr": pytest.approx(0.3),
                                                  "frac": 1.0, "peso": "balanced"}


def test_decode_no_meio_da_faixa():
    p = search.decode(SPACE, [0.5, 0.5, 0.5, 0.49])
    assert p["n"] == 300
    # na escala log o meio e a media geometrica
    assert p["lr"] == pytest.approx(np.sqrt(0.01 * 0.3))
    assert p["frac"] == 0.75
    assert p["peso"] is None


def _dados(n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    return X, (X[:, 0] + rng.normal(size=n) > 0).astype(int)


def test_avaliacao_igual_a_do_sklearn():
    X, y = _dados()
    cv = TimeSeriesSplit(n_splits=3)
    model = LogisticRegression()
    got = search.evaluate(model, [{"C": 0.01}], X, y, cv, {})
    esperado = cross_val_score(clone(model).set_params(C=0.01), X, y, cv=cv, scoring="roc_auc")
    assert got[0] == pytest.approx(esperado.mean())


def test_candidato_repetido_nao_treina_de_novo():
    X, y = _dados()
    cache = {}
    scores = search.evaluate(LogisticRegression(), [{"C": 1.0}, {"C": 0.1}, {"C": 1.0}], X, y,
                             TimeSeriesSplit(n_splits=3), cache)
    assert len(cache) == 2
    assert scores[0] == scores[2]


class Alvo(ClassifierMixin, BaseEstimator):
    # a AUC piora quanto mais longe de a=0.7 e com b errado
    def __init__(self, a=0.5, b="errado"):
        self.a = a
        self.b = b

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        ruido = 10 * abs(self.a - 0.7) + (0 if self.b == "certo" else 1)
        p = 1 / (1 + np.exp(-(X[:, 0] + ruido * X[:, 1])))
        return np.column_stack([1 - p, p])


@pytest.mark.parametrize("nome", list(search.SEARCHES))
def test_busca_acha_o_melhor_ponto(nome):
    X, y = _dados(600)
    space = {"a": uniform(0, 1), "b": ["errado", "certo", "outro"]}
    params, score = search.SEARCHES[nome](Alvo(), space, X, y, TimeSeriesSplit(n_splits=3),
                                          seed=0, budget=40)
    assert params["b"] == "certo"
    assert abs(params["a"] - 0.7) < 0.1
    cache = {}
    assert score == search.evaluate(Alvo(), [params], X, y, TimeSeriesSplit(n_splits=3), cache)[0]


@pytest.mark.parametrize("nome", list(search.SEARCHES))
def test_busca_e_reprodutivel_e_respeita_o_orcamento(nome, monkeypatch):
    X, y = _dados()
    avaliados = []
    original = search.evaluate

    def conta(model, candidates, *args):
        avaliados.extend(candidates)
        return original(model, candidates, *args)

    monkeypatch.setattr(search, "evaluate", conta)
    space = {"C": loguniform(1e-3, 1e2)}
    a = search.SEARCHES[nome](LogisticRegression(), space, X, y, TimeSeriesSplit(3), 1, 12, 4)
    assert len(avaliados) == 12
    assert a == search.SEARCHES[nome](LogisticRegression(), space, X, y, TimeSeriesSplit(3), 1,
                                      12, 4)
