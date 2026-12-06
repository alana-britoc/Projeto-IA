import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.models import lapredict_variants as lv


def _dados(n=2000, gigantes=0, seed=0):
    rng = np.random.default_rng(seed)
    la = rng.lognormal(3, 1.5, n)
    y = (np.log1p(la) + rng.normal(scale=1.5, size=n) > 4).astype(int)
    if gigantes:
        la = np.concatenate([la, np.full(gigantes, 1e6)])
        y = np.concatenate([y, np.zeros(gigantes, int)])
    return la[:, None], y


def test_teto_aprende_o_quantil_no_treino():
    t = lv.ClipQuantile(0.5).fit(np.array([[1.0], [2.0], [3.0], [100.0]]))
    assert t.upper_[0] == 2.5
    assert t.transform(np.array([[1.0], [1000.0]])).ravel().tolist() == [1.0, 2.5]


@pytest.mark.parametrize("nome", [lv.ORIGINAL, *lv.VARIANTS])
def test_todas_as_versoes_ordenam_bem_sem_outliers(nome):
    X, y = _dados()
    m = lv.build(nome).fit(X, y)
    assert lv.la_coef(m) > 0
    assert roc_auc_score(y, m.predict_proba(X)[:, 1]) > 0.7


def test_commits_gigantes_sem_defeito_invertem_o_original_mas_nao_as_robustas():
    X, y = _dados(gigantes=10)
    assert lv.la_coef(lv.build(lv.ORIGINAL).fit(X, y)) < 0
    for nome in lv.VARIANTS:
        assert lv.la_coef(lv.build(nome).fit(X, y)) > 0, nome


def test_posto_medio_no_treino():
    r = lv.Rank().fit(np.array([[10.0], [20.0], [20.0], [30.0]]))
    assert r.transform(np.array([[5.0], [20.0], [30.0], [99.0]])).ravel().tolist() == [
        0.0, 0.5, 0.875, 1.0]


def test_posto_so_depende_da_ordem():
    X, y = _dados()
    a = lv.build("lapredict_posto").fit(X, y).predict_proba(X)[:, 1]
    # transformacao monotona do la: mesmo posto, mesma previsao
    b = lv.build("lapredict_posto").fit(X ** 2, y).predict_proba(X ** 2)[:, 1]
    np.testing.assert_allclose(a, b, atol=1e-9)


def test_versao_desconhecida_da_erro():
    with pytest.raises(ValueError):
        lv.build("lapredict_x")
