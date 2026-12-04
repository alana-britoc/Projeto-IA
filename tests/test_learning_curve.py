import json

import numpy as np
import pandas as pd
import pytest

from src.data.loader import FEATURES
from src.evaluation import learning_curve as lc
from src.evaluation.plots import plot_learning_curve

LA = FEATURES.index("la")
PARAMS = {"lapredict": {}, "random_forest": {"n_estimators": 20},
          "hist_gradient_boosting": {"max_iter": 20}, "lightgbm": {"n_estimators": 20},
          "xgboost": {"n_estimators": 20}}


def _csvs(tmp_path):
    for model_name, params in PARAMS.items():
        pd.DataFrame([{"project": "qt", "setting": "WP", "seed": 0,
                       "best_params": json.dumps(params)}]).to_csv(
            tmp_path / f"experimentos_{model_name}.csv", index=False)


def _dados(n_hist, n_test, n_wp_train, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_hist + n_test, len(FEATURES)))
    y = (X[:, LA] > 0).astype(int)
    return {"X_train": X[:n_hist], "y_train": y[:n_hist], "X_test": X[n_hist:],
            "y_test": y[n_hist:], "n_wp_train": n_wp_train}


def test_tamanhos_em_relacao_ao_treino_atual():
    assert lc.train_sizes(100, 1000) == {"0.25x": 25, "0.5x": 50, "1x": 100, "2x": 200,
                                         "todo": 1000}


def test_tamanho_maior_que_o_historico_fica_de_fora():
    assert lc.train_sizes(100, 150) == {"0.25x": 25, "0.5x": 50, "1x": 100, "todo": 150}


@pytest.mark.parametrize("model_name", lc.MODELS)
def test_run_one_treina_cada_tamanho(tmp_path, model_name):
    _csvs(tmp_path)
    d = _dados(n_hist=800, n_test=200, n_wp_train=200)
    rows = lc.run_one(model_name, "qt", 0, d, metrics_dir=tmp_path)
    assert [r["treino"] for r in rows] == ["0.25x", "0.5x", "1x", "2x", "todo"]
    assert [r["n_treino"] for r in rows] == [50, 100, 200, 400, 800]
    assert all(r["auc"] > 0.8 for r in rows)


def test_run_one_usa_os_commits_mais_recentes(tmp_path):
    # nos commits antigos o la indica o contrario
    _csvs(tmp_path)
    d = _dados(n_hist=1000, n_test=200, n_wp_train=200)
    d["y_train"][:700] = 1 - d["y_train"][:700]
    rows = {r["treino"]: r["auc"] for r in lc.run_one("lapredict", "qt", 0, d, metrics_dir=tmp_path)}
    assert rows["1x"] > 0.9
    assert rows["todo"] < 0.1


def test_n_iter_refaz_a_busca_sem_ler_os_hiperparametros(monkeypatch):
    def falha(*args, **kwargs):
        raise AssertionError("não devia ler a busca original")

    monkeypatch.setattr(lc, "best_params", falha)
    d = _dados(n_hist=1000, n_test=200, n_wp_train=500)
    rows = lc.run_one("lightgbm", "qt", 0, d, n_iter=2)
    assert [r["n_treino"] for r in rows] == [125, 250, 500, 1000]
    assert rows[-1]["auc"] > 0.8


def _res():
    rows = []
    projetos = {"qt": {"0.25x": 25, "0.5x": 50, "1x": 100, "2x": 200, "todo": 300},
                "gerrit": {"0.25x": 25, "0.5x": 50, "1x": 100, "todo": 150}}
    for project, sizes in projetos.items():
        for model_name, base in (("xgboost", 0.74), ("lapredict", 0.70), ("lightgbm", 0.75)):
            for seed in (0, 1):
                for label, n in sizes.items():
                    auc = base + (0.02 if label == "todo" else 0) + seed / 100
                    rows.append({"model": model_name, "project": project, "seed": seed,
                                 "treino": label, "n_treino": n, "auc": auc, "pr_auc": auc - 0.3})
    return pd.DataFrame(rows)


def test_summary_so_usa_os_tamanhos_de_todos_os_projetos():
    s = lc.summary(_res())
    assert list(s.columns) == ["0.25x", "0.5x", "1x", "todo"]
    assert list(s.index) == ["lapredict", "lightgbm", "xgboost"]
    assert s.loc["lightgbm", "1x"] == pytest.approx(0.755)
    assert s.loc["lightgbm", "todo"] == pytest.approx(0.775)


def test_history_gain_compara_o_historico_todo_com_o_treino_atual():
    gain = lc.history_gain(_res())
    assert list(gain.columns) == ["gerrit", "qt"]
    assert gain.to_numpy() == pytest.approx(0.02)


def test_grafico_e_salvo(tmp_path):
    path = plot_learning_curve(_res(), path=tmp_path / "curva.png")
    assert path.exists() and path.stat().st_size > 0
