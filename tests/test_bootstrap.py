import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from src.evaluation import bootstrap as bs


def test_auc_igual_ao_roc_auc_score_inclusive_com_empates():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 300)
    score = rng.integers(0, 10, 300).astype(float)
    assert bs.auc(y, score) == pytest.approx(roc_auc_score(y, score))


def test_auc_sem_as_duas_classes_e_nan():
    assert np.isnan(bs.auc(np.zeros(5, int), np.arange(5.0)))


def test_semanas_vao_de_segunda_a_domingo():
    # 2024-01-01 e uma segunda
    datas = pd.to_datetime(["2024-01-01 00:00:00", "2024-01-07 23:00:00", "2024-01-08 00:00:00", "2024-01-20 00:00:00"])
    grupos = bs.week_groups(datas.to_numpy())
    assert [g.tolist() for g in grupos] == [[0, 1], [2], [3]]


def test_sorteio_por_semanas_leva_a_semana_inteira():
    datas = pd.date_range("2024-01-01", periods=70, freq="D").to_numpy()
    grupos = bs.week_groups(datas)
    idx = bs.resample(70, grupos, "semanas", np.random.default_rng(0))
    # cada semana sorteada entra com os 7 dias
    assert len(idx) == 70
    semanas = pd.DatetimeIndex(datas[idx]).to_period("W-SUN")
    assert all(n % 7 == 0 for n in pd.Series(semanas).value_counts())


def test_sorteio_simples_tem_o_tamanho_do_teste():
    idx = bs.resample(50, None, "simples", np.random.default_rng(0))
    assert len(idx) == 50 and idx.min() >= 0 and idx.max() < 50


def test_metodo_desconhecido_da_erro():
    with pytest.raises(ValueError):
        bs.resample(10, None, "outro", np.random.default_rng(0))


def _teste(n=1500, ganho=1.0, seed=0, dias=300):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    base = y + rng.normal(scale=2.0, size=n)
    prob = y * (1 + ganho) + rng.normal(scale=2.0, size=n)
    datas = pd.to_datetime("2024-01-01") + pd.to_timedelta(np.sort(rng.integers(0, dias, n)),
                                                           unit="D")
    return y, prob, base, datas.to_numpy()


def test_bootstrap_pareado_usa_os_mesmos_commits():
    y, _, base, datas = _teste()
    # modelo igual ao baseline: diferenca zero em todo sorteio
    for metodo in bs.METHODS:
        diffs = bs.paired_bootstrap(y, base, base, datas, metodo, n_boot=50)
        assert np.allclose(diffs, 0)


def test_intervalo_cobre_a_diferenca_e_separa_um_ganho_claro():
    y, prob, base, datas = _teste(ganho=1.0)
    diffs = bs.paired_bootstrap(y, prob, base, datas, "simples", n_boot=300)
    lo, hi = bs.interval(diffs)
    diff = bs.auc(y, prob) - bs.auc(y, base)
    assert lo < diff < hi
    assert lo > 0


def test_sem_ganho_o_intervalo_cruza_o_zero():
    y, prob, base, datas = _teste(ganho=0.0)
    lo, hi = bs.interval(bs.paired_bootstrap(y, prob, base, datas, "semanas", n_boot=300))
    assert lo < 0 < hi


def test_mesma_seed_mesmo_intervalo():
    y, prob, base, datas = _teste()
    a = bs.paired_bootstrap(y, prob, base, datas, "semanas", n_boot=30, seed=1)
    b = bs.paired_bootstrap(y, prob, base, datas, "semanas", n_boot=30, seed=1)
    assert np.array_equal(a, b)


def test_semanas_correlacionadas_alargam_o_intervalo():
    # dentro de cada semana o modelo acerta ou erra junto: o simples subestima a incerteza
    rng = np.random.default_rng(0)
    n_sem, por_sem = 40, 40
    y = rng.integers(0, 2, n_sem * por_sem)
    efeito = np.repeat(rng.normal(scale=1.5, size=n_sem), por_sem)
    base = y + rng.normal(size=len(y))
    prob = y * (1 + efeito) + rng.normal(size=len(y))
    datas = (pd.to_datetime("2024-01-01")
             + pd.to_timedelta(np.repeat(np.arange(n_sem) * 7, por_sem), unit="D")).to_numpy()
    larg = {}
    for metodo in bs.METHODS:
        lo, hi = bs.interval(bs.paired_bootstrap(y, prob, base, datas, metodo, n_boot=300))
        larg[metodo] = hi - lo
    assert larg["semanas"] > 1.5 * larg["simples"]


def _probs():
    rows = []
    for p in ["qt", "go"]:
        y, prob, base, datas = _teste(seed=len(p), ganho=1.0 if p == "qt" else 0.0)
        rows.append(pd.DataFrame({"project": p, "setting": "WP", "_id": range(len(y)),
                                  "date": datas, "bug": y, "lapredict": base,
                                  "lightgbm": prob}))
    return pd.concat(rows, ignore_index=True)


def test_run_gera_uma_linha_por_modelo_projeto_cenario_e_metodo():
    res = bs.run(_probs(), models=["lightgbm"], n_boot=100)
    assert len(res) == 2 * 2
    assert {"model", "project", "setting", "diferenca", "ic_inferior",
            "ic_superior", "metodo"} <= set(res.columns)
    assert (res["ic_inferior"] <= res["ic_superior"]).all()


def test_projetos_com_intervalo_acima_de_zero():
    res = bs.run(_probs(), models=["lightgbm"], n_boot=200)
    assert bs.above_zero(res).loc["lightgbm", "WP"] == 1


def test_razao_das_larguras():
    r = bs.width_ratio(bs.run(_probs(), models=["lightgbm"], n_boot=100))
    assert len(r) == 2 and (r > 0).all()


def test_predict_treina_com_os_best_params(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)

    def fake_split(project, setting, features=None):
        X = rng.normal(size=(300, 14))
        y = (X[:, 4] + rng.normal(size=300) > 0).astype(int)
        return {"X_train": X[:240], "y_train": y[:240], "X_test": X[240:], "y_test": y[240:],
                "ids_test": np.arange(60), "effort_test": np.ones(60),
                "dates_test": pd.date_range("2024-01-01", periods=60).to_numpy()}

    monkeypatch.setattr(bs, "load_split", fake_split)
    for m, p in {"lapredict": {}, "lightgbm": {"n_estimators": 10}}.items():
        pd.DataFrame([{"model": m, "project": "qt", "setting": "WP", "seed": 0,
                       "best_params": json.dumps(p)}]).to_csv(
            tmp_path / f"experimentos_{m}.csv", index=False)
    out = bs.predict("qt", "WP", ["lapredict", "lightgbm"], metrics_dir=tmp_path)
    assert len(out) == 60
    assert out[["lapredict", "lightgbm"]].apply(lambda c: c.between(0, 1)).all().all()


def test_grafico_do_bootstrap(tmp_path):
    from src.evaluation import plots
    res = bs.run(_probs(), models=["lightgbm"], n_boot=50)
    path = plots.plot_bootstrap(res, tmp_path / "b.png")
    assert path.exists() and path.stat().st_size > 0
