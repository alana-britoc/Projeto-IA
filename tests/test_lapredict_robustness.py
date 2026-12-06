import numpy as np
import pandas as pd
import pytest

from src.evaluation import lapredict_robustness as lr


def _split(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    la = rng.lognormal(3, 1.5, n)
    y = (np.log1p(la) + rng.normal(scale=1.5, size=n) > 4).astype(int)
    X = la[:, None]
    return {"X_train": X[:800], "y_train": y[:800], "X_test": X[800:], "y_test": y[800:],
            "effort_test": la[800:] + 1}


@pytest.mark.parametrize("nome", lr.NAMES)
def test_evaluate_registra_coeficiente_e_metricas(nome):
    r = lr.evaluate(nome, _split())
    assert r["model"] == nome and r["coef_la"] > 0
    assert {"auc", "pr_auc", "f1", "mcc", "popt", "recall_20"} <= set(r)


def test_injecao_poe_gigantes_sem_defeito_so_no_treino():
    d = _split()
    dk = lr.inject(d, 3)
    assert len(dk["y_train"]) == 803
    assert dk["X_train"][:3].ravel().tolist() == [lr.GIANT_LA] * 3
    assert dk["y_train"][:3].tolist() == [0, 0, 0]
    assert np.array_equal(dk["X_test"], d["X_test"])


def test_gigantes_invertem_o_original_e_nao_o_log():
    dk = lr.inject(_split(), 20)
    assert lr.evaluate("lapredict", dk)["coef_la"] < 0
    assert lr.evaluate("lapredict_log", dk)["coef_la"] > 0
    assert lr.evaluate("lapredict_posto", dk)["coef_la"] > 0


def test_menor_k_que_inverte():
    inj = pd.DataFrame({"project": ["qt"] * 4, "k": [0, 1, 5, 10],
                        "model": ["lapredict"] * 4, "coef_la": [0.3, 0.1, -0.2, -0.5]})
    assert lr.first_inversion(inj).loc["lapredict", "qt"] == 5


def _res():
    rows = []
    for d, pares in [("artigo", ["WP", "CP", "CP_crono"]), ("apachejit", ["WP"])]:
        for p in ["a", "b", "c", "d", "e", "f", "g"]:
            for par in pares:
                for m, auc, coef in [("lapredict", 0.70, -0.1 if p == "a" else 0.2),
                                     ("lapredict_log", 0.70, 0.2),
                                     ("lapredict_teto", 0.70, 0.2),
                                     ("lapredict_posto", 0.70, 0.2),
                                     ("lightgbm", 0.75 + 0.001 * ord(p), np.nan)]:
                    rows.append({"dataset": d, "project": p, "par": par, "model": m,
                                 "auc": auc, "pr_auc": auc, "coef_la": coef})
    return pd.DataFrame(rows)


def test_no_artigo_os_pares_sao_wp_e_cp():
    sub = lr.pairs(_res(), "artigo")
    assert set(sub["par"]) == {"WP", "CP"}
    assert set(lr.pairs(_res(), "apachejit")["par"]) == {"WP"}


def test_conta_os_coeficientes_negativos():
    neg = lr.negative_coefs(_res())
    assert neg.loc["lapredict", "artigo"] == 3
    assert neg.loc["lapredict_log", "artigo"] == 0
    assert neg.loc["pares", "artigo"] == 21 and neg.loc["pares", "apachejit"] == 7


def test_testes_contra_o_original_e_contra_o_lightgbm():
    t = lr.tests(_res())
    assert set(t["contra"]) == {"lapredict", "lightgbm"}
    lgbm = t[(t["contra"] == "lightgbm") & (t["dataset"] == "artigo") & (t["metric"] == "auc")]
    assert (lgbm["n"] == 14).all() and (lgbm["verdict"] == "perde").all()
    orig = t[(t["contra"] == "lapredict") & (t["metric"] == "auc")]
    assert (orig["verdict"] == "empate").all()
