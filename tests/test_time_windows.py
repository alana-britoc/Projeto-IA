import json

import numpy as np
import pandas as pd
import pytest

from src.data.loader import FEATURES
from src.evaluation import time_windows as tw

T = pd.Timestamp


def _datas(inicio, fim, n):
    return pd.date_range(inicio, fim, periods=n).to_numpy()


def test_janelas_sao_semestres_depois_de_dois_anos():
    datas = _datas("2011-01-03", "2014-03-10", 100)
    assert tw.windows(datas) == [(T("2013-01-01"), T("2013-07-01")),
                                 (T("2013-07-01"), T("2014-01-01")),
                                 (T("2014-01-01"), T("2014-07-01"))]


def test_inicio_do_historico_vai_pro_semestre_mais_proximo():
    # 03/01/2011 (a maioria dos projetos) e 31/12/2010 (openstack) dao a mesma 1a janela
    assert tw.windows(_datas("2011-01-03", "2014-01-01", 50))[0][0] == T("2013-01-01")
    assert tw.windows(_datas("2010-12-31", "2014-01-01", 50))[0][0] == T("2013-01-01")
    # comecando em maio, o semestre mais proximo e julho
    assert tw.windows(_datas("2011-05-15", "2014-01-01", 50))[0][0] == T("2013-07-01")


def test_rotulo_da_janela():
    assert tw.label(T("2015-01-01")) == "2015-1"
    assert tw.label(T("2015-07-01")) == "2015-2"


def _linha_do_tempo(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    X = np.abs(rng.normal(size=(n, len(FEATURES)))) * 10
    la = FEATURES.index("la")
    y = (X[:, la] + rng.normal(scale=8, size=n) > 10).astype(int)
    return {"X": X, "y": y, "dates": _datas("2011-01-01", "2014-12-31", n),
            "effort": X[:, la] + X[:, FEATURES.index("ld")]}


@pytest.fixture
def metrics_dir(tmp_path):
    params = {"lapredict": {}, "lightgbm": {"n_estimators": 20},
              "random_forest": {"n_estimators": 20}}
    for model, p in params.items():
        pd.DataFrame([{"model": model, "project": "qt", "setting": "WP", "seed": 0,
                       "best_params": json.dumps(p)}]).to_csv(
            tmp_path / f"experimentos_{model}.csv", index=False)
    return tmp_path


def test_treino_so_tem_commits_anteriores_a_janela(metrics_dir, monkeypatch):
    d = _linha_do_tempo()
    vistos = []
    original = tw.fit

    def fit_espiao(model_name, params, X, y, seed):
        vistos.append(len(y))
        return original(model_name, params, X, y, seed)

    monkeypatch.setattr(tw, "fit", fit_espiao)
    res = pd.DataFrame(tw.run_project("qt", d, ["lapredict", "lightgbm"], 0, metrics_dir))
    # 4 anos com 2 de aquecimento: 4 semestres de teste
    assert list(res["janela"].unique()) == ["2013-1", "2013-2", "2014-1", "2014-2"]
    for _, r in res[res["model"] == "lapredict"].iterrows():
        anteriores = int((d["dates"] < np.datetime64(r["inicio"])).sum())
        assert r["n_treino"] == anteriores
    # o treino cresce a cada janela
    assert vistos[::2] == sorted(vistos[::2])
    assert res[["auc", "pr_auc", "popt", "recall_20"]].apply(lambda c: c.between(0, 1)).all().all()


def test_janela_pequena_ou_sem_defeito_fica_de_fora(metrics_dir):
    d = _linha_do_tempo()
    ultima = d["dates"] >= np.datetime64("2014-07-01")
    d["y"] = np.where(ultima, 0, d["y"])
    res = pd.DataFrame(tw.run_project("qt", d, ["lapredict"], 0, metrics_dir))
    assert "2014-2" not in set(res["janela"])


def test_lapredict_so_usa_o_la(metrics_dir, monkeypatch):
    d = _linha_do_tempo()
    shapes = []
    original = tw.fit
    monkeypatch.setattr(tw, "fit", lambda m, p, X, y, s: shapes.append(X.shape[1])
                        or original(m, p, X, y, s))
    tw.run_project("qt", d, ["lapredict", "random_forest"], 0, metrics_dir)
    assert set(shapes[::2]) == {1} and set(shapes[1::2]) == {14}


def _resultado():
    rows = []
    for p in ["qt", "go"]:
        for j in range(6):
            for model, ganho in [("lapredict", 0.0), ("lightgbm", 0.03), ("xgboost", 0.0)]:
                v = 0.7 + ganho + (j * 0.001 if model == "xgboost" else 0)
                rows.append({"model": model, "project": p, "janela": f"{2013 + j // 2}-{j % 2 + 1}",
                             "auc": v + j * 0.01, "pr_auc": v, "popt": v, "recall_20": v})
    return pd.DataFrame(rows)


def test_ganho_e_a_diferenca_para_o_lapredict_no_mesmo_par():
    g = tw.gains(_resultado())
    assert set(g["model"]) == {"lightgbm", "xgboost"}
    np.testing.assert_allclose(g[g["model"] == "lightgbm"]["auc"], 0.03)
    assert len(g) == 2 * 2 * 6


def test_testes_usam_todos_os_pares_com_holm():
    t = tw.tests(_resultado())
    auc = t[t["metric"] == "auc"].set_index("model")
    assert auc.loc["lightgbm", "n"] == 12
    assert auc.loc["lightgbm", "verdict"] == "supera"
    assert (t["p_holm"] >= t["p_value"]).all()
    assert set(t["metric"]) == set(tw.METRICS)


def test_ganho_por_ano():
    a = tw.by_year(_resultado())
    assert list(a.columns) == [2013, 2014, 2015]
    np.testing.assert_allclose(a.loc["lightgbm"], 0.03)


def test_grafico_das_janelas(tmp_path):
    res = _resultado().assign(inicio=lambda d: d["janela"].map(
        lambda j: f"{j[:4]}-{'01' if j.endswith('1') else '07'}-01"))
    from src.evaluation import plots
    path = plots.plot_time_windows(res, {"qt": T("2014-01-01")}, tmp_path / "j.png")
    assert path.exists() and path.stat().st_size > 0


def test_registra_o_coeficiente_do_la_so_no_lapredict(metrics_dir):
    res = pd.DataFrame(tw.run_project("qt", _linha_do_tempo(), ["lapredict", "lightgbm"], 0,
                                      metrics_dir))
    base = res[res["model"] == "lapredict"]
    # no dado sintetico o defeito cresce com o la
    assert (base["coef_la"] > 0).all()
    assert res[res["model"] == "lightgbm"]["coef_la"].isna().all()


def test_lapredict_invertido_por_commits_gigantes_sem_defeito(metrics_dir):
    # o caso do openstack: poucos commits enormes sem defeito viram o sinal do coeficiente
    d = _linha_do_tempo()
    la = FEATURES.index("la")
    gigantes = np.arange(0, 600, 60)
    d["X"][gigantes, la] = 1e6
    d["y"][gigantes] = 0
    res = pd.DataFrame(tw.run_project("qt", d, ["lapredict"], 0, metrics_dir))
    assert (res["coef_la"] < 0).any()
    assert tw.inverted(res) == set(zip(res.loc[res["coef_la"] < 0, "project"],
                                       res.loc[res["coef_la"] < 0, "janela"]))


def test_drop_pairs_tira_o_par_de_todos_os_modelos():
    res = _resultado()
    sem = tw.drop_pairs(res, {("qt", "2013-1")})
    assert len(sem) == len(res) - 3
    assert not ((sem["project"] == "qt") & (sem["janela"] == "2013-1")).any()
    assert tw.tests(sem).query("metric == 'auc' and model == 'lightgbm'")["n"].item() == 11
