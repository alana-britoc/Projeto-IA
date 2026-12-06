import numpy as np
import pandas as pd
import pytest

from src.data.apachejit import FEATURES_APACHE
from src.evaluation import apachejit_experiment as ax


def fake_split(project, setting, features):
    assert "lt" not in features
    rng = np.random.default_rng(len(project))
    X = rng.normal(size=(240, len(features)))
    y = (X[:, 0] + rng.normal(size=240) > 0).astype(int)
    return {"X_train": X[:200], "y_train": y[:200], "X_test": X[200:], "y_test": y[200:],
            "ids_test": np.arange(40), "effort_test": rng.integers(1, 50, 40).astype(float),
            "dates_test": np.arange(40)}


def test_run_salva_fora_do_padrao_experimentos_e_pula_o_que_ja_rodou(tmp_path, capsys):
    ax.run(["lapredict", "lightgbm"], ["camel", "kafka"], [0], n_iter=2, metrics_dir=tmp_path,
           split=fake_split)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["apachejit_lapredict.csv",
                                                          "apachejit_lightgbm.csv"]
    res = ax.load(["lapredict", "lightgbm"], tmp_path)
    assert len(res) == 4 and set(res["setting"]) == {"WP"}
    capsys.readouterr()
    ax.run(["lapredict"], ["camel", "kafka"], [0], metrics_dir=tmp_path, split=fake_split)
    assert capsys.readouterr().out == ""


def test_sem_resultados_da_erro(tmp_path):
    with pytest.raises(FileNotFoundError):
        ax.load(metrics_dir=tmp_path)


def _res():
    rows = []
    for i, p in enumerate(["a", "b", "c", "d", "e", "f", "g", "h"]):
        for seed in (0, 1):
            for model, ganho in [("lapredict", 0.0), ("lightgbm", 0.05), ("xgboost", -0.001)]:
                v = 0.6 + i * 0.01 + ganho + seed * 0.001
                rows.append({"model": model, "project": p, "setting": "WP", "seed": seed,
                             **{m: v for m in ax.METRICS}})
    return pd.DataFrame(rows)


def test_resumo_media_dos_projetos_e_contagem_acima_do_lapredict():
    s = ax.summarize(_res())
    assert s.index[0] == "lightgbm"
    assert s.loc["lightgbm", "projetos_acima_auc"] == 8
    assert s.loc["xgboost", "projetos_acima_auc"] == 0
    assert s.loc["lightgbm", "auc"] - s.loc["lapredict", "auc"] == pytest.approx(0.05)


def test_testes_usam_os_projetos_como_pares():
    t = ax.tests(_res())
    auc = t[t["metric"] == "auc"].set_index("model")
    assert auc.loc["lightgbm", "n"] == 8
    assert auc.loc["lightgbm", "wins"] == 8
    assert auc.loc["lightgbm", "verdict"] == "supera"
    assert (t["p_holm"] >= t["p_value"]).all()


def test_features_do_apachejit():
    assert len(FEATURES_APACHE) == 13
