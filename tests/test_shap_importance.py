import json

import numpy as np
import pandas as pd
import pytest

from src.data.loader import FEATURES
from src.evaluation import shap_importance as si
from src.evaluation.plots import plot_shap_beeswarm

LA, LD = FEATURES.index("la"), FEATURES.index("ld")
PARAMS = {"random_forest": {"n_estimators": 30, "max_depth": 5},
          "hist_gradient_boosting": {"max_iter": 50}, "lightgbm": {"n_estimators": 50}}


def _dados(n, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, len(FEATURES)))
    # la aumenta o risco e ld diminui
    y = (X[:, LA] - X[:, LD] > 0).astype(int)
    return X, y


def test_amostra_pega_tudo_quando_o_teste_e_pequeno():
    assert list(si.sample(5, size=10)) == [0, 1, 2, 3, 4]


def test_amostra_sem_repeticao_em_ordem_e_fixa():
    idx = si.sample(100, size=10)
    assert len(set(idx)) == 10
    assert list(idx) == sorted(idx)
    assert list(idx) == list(si.sample(100, size=10))


@pytest.mark.parametrize("model_name", si.MODELS)
def test_shap_acha_as_features_do_rotulo_e_a_direcao(model_name):
    X, y = _dados(1500)
    model = si.fit(model_name, PARAMS[model_name], X[:1000], y[:1000])
    sv = si.shap_values(model, X[1000:])
    assert sv.shape == (500, len(FEATURES))
    s = si.summarize(sv, X[1000:]).set_index("feature")
    assert set(s["shap_abs_mean"].nlargest(2).index) == {"la", "ld"}
    assert s.loc["la", "direcao"] > 0.5
    assert s.loc["ld", "direcao"] < -0.5


def test_feature_constante_fica_sem_direcao():
    X = np.zeros((10, len(FEATURES)))
    assert si.summarize(np.zeros_like(X), X)["direcao"].isna().all()


def test_percentis_por_coluna():
    X = np.array([[1.0, 30.0], [3.0, 10.0], [2.0, 20.0]])
    np.testing.assert_allclose(si.percentiles(X), [[1 / 3, 1], [1, 1 / 3], [2 / 3, 2 / 3]])


def test_run_one_junta_os_tres_modelos(tmp_path, monkeypatch):
    for model_name, params in PARAMS.items():
        pd.DataFrame([{"project": "qt", "setting": "WP", "seed": 0,
                       "best_params": json.dumps(params)}]).to_csv(
            tmp_path / f"experimentos_{model_name}.csv", index=False)
    X, y = _dados(700)

    def fake_split(project, setting, features):
        return {"X_train": X[:500], "y_train": y[:500], "X_test": X[500:], "y_test": y[500:]}

    monkeypatch.setattr(si, "load_split", fake_split)
    res, amostra, raw = si.run_one("qt", "WP", metrics_dir=tmp_path)
    assert list(res.columns) == ["model", "project", "setting", "feature", "shap_abs_mean",
                                 "direcao"]
    assert len(res) == 3 * len(FEATURES)
    assert set(raw) == set(si.MODELS)
    assert amostra.shape == (200, len(FEATURES))


def _res():
    rows = []
    for model_name in si.MODELS:
        for setting in ("WP", "CP"):
            for i, feature in enumerate(FEATURES):
                rows.append({"model": model_name, "project": "qt", "setting": setting,
                             "feature": feature, "shap_abs_mean": 1.0 if feature == "la" else i / 100,
                             "direcao": 0.5})
    return pd.DataFrame(rows)


def _perm():
    rows = []
    for model_name in ("random_forest", "hist_gradient_boosting"):
        for i, feature in enumerate(FEATURES):
            rows.append({"model": model_name, "project": "qt", "setting": "WP", "feature": feature,
                         "importance_mean": 1.0 if feature == "la" else i / 100,
                         "importance_std": 0.0})
    return pd.DataFrame(rows)


def test_compare_rankings_junta_shap_e_permutacao():
    rank = si.compare_rankings(_res(), _perm())
    assert (rank.groupby("model")["feature"].first() == "la").all()
    assert rank.loc[rank["model"] == "lightgbm", "posicao_permutacao"].isna().all()
    assert si.rank_agreement(rank) == pytest.approx({"hist_gradient_boosting": 1.0,
                                                     "random_forest": 1.0})


def test_main_salva_os_csvs_e_o_grafico(tmp_path, monkeypatch):
    X, y = _dados(700)
    monkeypatch.setattr(si, "load_split", lambda p, s, f: {
        "X_train": X[:500], "y_train": y[:500], "X_test": X[500:], "y_test": y[500:]})
    monkeypatch.setattr(si, "best_params", lambda m, p, s, metrics_dir: PARAMS[m])
    monkeypatch.setattr(si, "OUTPUT", tmp_path / "shap.csv")
    monkeypatch.setattr(si, "RANKING", tmp_path / "ranking.csv")
    monkeypatch.setattr(si, "PERMUTATION", tmp_path / "perm.csv")
    monkeypatch.setattr(si.plots, "FIGURES_DIR", tmp_path)
    monkeypatch.setattr("sys.argv", ["shap_importance", "--projects", "qt", "jdt"])
    _perm().to_csv(tmp_path / "perm.csv", index=False)
    si.main()
    assert len(pd.read_csv(tmp_path / "shap.csv")) == 2 * 2 * 3 * len(FEATURES)
    assert len(pd.read_csv(tmp_path / "ranking.csv")) == 3 * len(FEATURES)
    assert (tmp_path / "shap_beeswarm.png").exists()


def test_grafico_e_salvo(tmp_path):
    rng = np.random.default_rng(0)
    data = {m: (rng.normal(size=(50, len(FEATURES))), rng.uniform(size=(50, len(FEATURES))))
            for m in si.MODELS}
    path = plot_shap_beeswarm(data, {m: FEATURES for m in si.MODELS}, path=tmp_path / "shap.png")
    assert path.exists() and path.stat().st_size > 0
