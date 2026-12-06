"""Versoes robustas do LApredict (#66)

O LApredict e uma regressao logistica so com o la. Como o la entra cru, poucos commits enormes
sem defeito (dezenas de milhares de linhas) podem deixar o coeficiente negativo, e o modelo passa
a dizer que commit maior tem menos risco (#54, openstack ate 2015). As versoes abaixo mudam so a
escala do la antes da regressao:

- log: log(1 + la), que encolhe os valores enormes
- teto: la limitado ao percentil 99 do treino
- posto: a posicao do la no treino (de 0 a 1), que so olha a ordem, como as arvores

O LApredict original continua nos resultados principais, porque e o modelo do artigo.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.models.registry import get_model

ORIGINAL = "lapredict"
VARIANTS = ["lapredict_log", "lapredict_teto", "lapredict_posto"]


class ClipQuantile(TransformerMixin, BaseEstimator):
    """Limita cada coluna ao quantil `q` aprendido no treino."""

    def __init__(self, q=0.99):
        self.q = q

    def fit(self, X, y=None):
        self.upper_ = np.quantile(np.asarray(X, dtype=float), self.q, axis=0)
        return self

    def transform(self, X):
        return np.minimum(np.asarray(X, dtype=float), self.upper_)


class Rank(TransformerMixin, BaseEstimator):
    """Posicao de cada valor entre os do treino, de 0 a 1 (posto medio nos empates)."""

    def fit(self, X, y=None):
        self.sorted_ = np.sort(np.asarray(X, dtype=float), axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        n = len(self.sorted_)
        cols = [(np.searchsorted(self.sorted_[:, j], X[:, j], "left")
                 + np.searchsorted(self.sorted_[:, j], X[:, j], "right")) / (2 * n)
                for j in range(X.shape[1])]
        return np.column_stack(cols)


def _logistic(seed):
    return LogisticRegression(max_iter=7000, random_state=seed)


def build(name, seed=0):
    """Pipeline do LApredict original ou de uma versao robusta. Todas usam so o la."""
    if name == ORIGINAL:
        return get_model(ORIGINAL, seed)[1]
    if name == "lapredict_log":
        step = FunctionTransformer(np.log1p)
    elif name == "lapredict_teto":
        step = ClipQuantile(0.99)
    elif name == "lapredict_posto":
        step = Rank()
    else:
        raise ValueError(f"versão desconhecida do LApredict: {name}")
    return make_pipeline(step, StandardScaler(), _logistic(seed))


def la_coef(model):
    """Coeficiente do la na regressao logistica (ultimo passo do pipeline)."""
    return float(model[-1].coef_.ravel()[0])
