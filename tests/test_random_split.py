import json

import numpy as np
import pandas as pd
import pytest

from src.data.loader import FEATURES, PROJECTS
from src.evaluation import random_split as rs
from src.evaluation.plots import plot_random_split

LA = FEATURES.index("la")
PARAMS = {"lapredict": {}, "lightgbm": {"n_estimators": 30}}


def _csvs(tmp_path):
    for model_name, params in PARAMS.items():
        pd.DataFrame([{"project": "qt", "setting": "WP", "seed": 0,
                       "best_params": json.dumps(params)}]).to_csv(
            tmp_path / f"experimentos_{model_name}.csv", index=False)


def test_cronologica_treina_no_passado_e_testa_no_futuro():
    tr, te = rs.split_idx(100, "cronologica", seed=0)
    assert list(tr) == list(range(80))
    assert list(te) == list(range(80, 100))


def test_aleatoria_usa_cada_commit_uma_vez():
    tr, te = rs.split_idx(100, "aleatoria", seed=0)
    assert len(tr) == 80 and len(te) == 20
    assert sorted(np.concatenate([tr, te])) == list(range(100))
    assert te.min() < 80


def test_aleatoria_muda_com_a_seed():
    a, _ = rs.split_idx(100, "aleatoria", seed=0)
    b, _ = rs.split_idx(100, "aleatoria", seed=0)
    c, _ = rs.split_idx(100, "aleatoria", seed=1)
    assert list(a) == list(b)
    assert list(a) != list(c)


@pytest.mark.parametrize("model_name", rs.MODELS)
def test_run_one_devolve_as_duas_divisoes(tmp_path, model_name):
    _csvs(tmp_path)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(600, len(FEATURES)))
    y = (X[:, LA] > 0).astype(int)
    rows = rs.run_one(model_name, "qt", 0, X, y, metrics_dir=tmp_path)
    assert [r["divisao"] for r in rows] == rs.SPLITS
    assert all(r["auc"] > 0.9 for r in rows)
    assert {"model", "project", "seed", "defeitos_treino", "defeitos_teste"} <= set(rows[0])


def test_aleatoria_esconde_mudanca_no_tempo(tmp_path):
    # no fim do projeto o la passa a indicar o contrario
    _csvs(tmp_path)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, len(FEATURES)))
    y = (X[:, LA] > 0).astype(int)
    y[800:] = 1 - y[800:]
    crono, aleat = rs.run_one("lapredict", "qt", 0, X, y, metrics_dir=tmp_path)
    assert crono["auc"] < 0.1
    assert aleat["auc"] > crono["auc"] + 0.4


def _res():
    rows = []
    for model_name, base in (("lapredict", 0.70), ("lightgbm", 0.75)):
        for project in PROJECTS:
            for seed in (0, 1):
                rows.append({"model": model_name, "project": project, "seed": seed,
                             "divisao": "cronologica", "auc": base})
                rows.append({"model": model_name, "project": project, "seed": seed,
                             "divisao": "aleatoria", "auc": base + 0.05 + seed / 100})
    return pd.DataFrame(rows)


def test_summary_calcula_a_inflacao_pela_media_das_seeds():
    s = rs.summary(_res())
    assert list(s.columns) == ["model", "project", "cronologica", "aleatoria", "inflacao"]
    assert len(s) == 2 * len(PROJECTS)
    assert s["inflacao"].to_numpy() == pytest.approx(0.055)


def test_model_gap_compara_os_modelos_em_cada_divisao():
    gap = rs.model_gap(_res())
    assert list(gap.index) == rs.SPLITS
    assert gap["cronologica"] == pytest.approx(0.05)
    assert gap["aleatoria"] == pytest.approx(0.05)


def test_grafico_e_salvo(tmp_path):
    path = plot_random_split(_res(), path=tmp_path / "divisao.png")
    assert path.exists() and path.stat().st_size > 0
