import numpy as np
import pandas as pd
import pytest

from src.data import loader


def _commits(n, start, la):
    # CSV no formato do dataset: _id, date, bug e as 14 features
    df = pd.DataFrame({f: 1.0 for f in loader.FEATURES}, index=range(n))
    df["_id"] = [f"c{start + i}" for i in range(n)]
    df["date"] = [start + i for i in range(n)]
    df["bug"] = [i % 2 for i in range(n)]
    df["la"] = la
    df["ld"] = 2.0
    return df


@pytest.fixture
def raw(tmp_path, monkeypatch):
    (tmp_path / "qt" / "cross").mkdir(parents=True)
    _commits(10, 0, np.arange(10.0)).to_csv(tmp_path / "qt" / "qt_k_feature.csv", index=False)
    _commits(6, 100, 5.0).to_csv(tmp_path / "qt" / "cross" / "k_train.csv", index=False)
    _commits(4, 200, 7.0).to_csv(tmp_path / "qt" / "cross" / "k_test.csv", index=False)
    monkeypatch.setattr(loader, "RAW", tmp_path)
    return tmp_path


def test_wp_separa_80_20_em_ordem(raw):
    d = loader.load_split("qt", "WP")
    assert len(d["y_train"]) == 8 and len(d["y_test"]) == 2
    assert list(d["ids_test"]) == ["c8", "c9"]


def test_esforco_do_teste_e_la_mais_ld(raw):
    # #25: o esforco vem das linhas do commit, mesmo quando o modelo so usa o la (LApredict)
    d = loader.load_split("qt", "WP", features=["la"])
    assert list(d["effort_test"]) == [8 + 2, 9 + 2]
    assert list(loader.load_split("qt", "CP")["effort_test"]) == [9.0] * 4


def test_setting_invalido_da_erro(raw):
    with pytest.raises(ValueError):
        loader.load_split("qt", "XX")


def test_cp_crono_so_treina_com_commits_anteriores_ao_teste(raw):
    # #24: treino CP com datas 100 a 105 e teste comecando em 103
    _commits(6, 100, 5.0).to_csv(raw / "qt" / "cross" / "k_train.csv", index=False)
    _commits(4, 103, 7.0).to_csv(raw / "qt" / "cross" / "k_test.csv", index=False)
    cp = loader.load_split("qt", "CP")
    crono = loader.load_split("qt", "CP_crono")
    assert len(cp["y_train"]) == 6
    assert len(crono["y_train"]) == 3
    # o teste e o mesmo do CP
    assert list(crono["ids_test"]) == list(cp["ids_test"])
    assert list(crono["effort_test"]) == list(cp["effort_test"])


def test_cenarios_disponiveis():
    assert loader.SETTINGS == ["WP", "CP", "CP_crono"]


def _historico(raw, antigos):
    (raw / "qt" / "50k").mkdir()
    df = pd.concat([antigos, pd.read_csv(raw / "qt" / "qt_k_feature.csv")])
    df.to_csv(raw / "qt" / "50k" / "qt_k_feature.csv", index=False)


def test_historico_junta_os_commits_antigos_e_mantem_o_teste(raw):
    _historico(raw, _commits(5, -5, 0.0))
    d = loader.load_history("qt")
    wp = loader.load_split("qt", "WP")
    assert len(d["y_train"]) == 5 + 8
    assert d["n_wp_train"] == 8
    assert np.array_equal(d["X_test"], wp["X_test"])
    assert np.array_equal(d["X_train"][-8:], wp["X_train"])


def test_historico_que_nao_termina_no_teste_da_erro(raw):
    _historico(raw, _commits(5, -5, 0.0))
    df = pd.read_csv(raw / "qt" / "50k" / "qt_k_feature.csv").iloc[:-1]
    df.to_csv(raw / "qt" / "50k" / "qt_k_feature.csv", index=False)
    with pytest.raises(ValueError):
        loader.load_history("qt")


def test_features_de_tempo_vem_da_data_em_utc(raw):
    df = _commits(10, 0, 1.0)
    # sexta 05/01/2024 18:30 e domingo 07/01/2024 23:59, em UTC
    df["date"] = [1704479400, 1704671940] * 5
    df.to_csv(raw / "qt" / "qt_k_feature.csv", index=False)
    d = loader.load_split("qt", "WP", loader.FEATURES + loader.TIME_FEATURES)
    assert d["X_train"].shape[1] == 16
    assert d["X_train"][:2, -2:].tolist() == [[4, 18], [6, 23]]
    # o padrao continua so com as de Kamei
    assert loader.load_split("qt", "WP")["X_train"].shape[1] == 14


@pytest.mark.parametrize("rotulo", ["bug", "__"])
def test_rotulo_nao_entra_como_feature(raw, rotulo):
    with pytest.raises(ValueError):
        loader.load_split("qt", "WP", loader.FEATURES + [rotulo])


def test_linha_do_tempo_traz_todo_o_historico_com_data_e_esforco(raw):
    # #54: as janelas de tempo cortam o historico completo pela data
    _historico(raw, _commits(5, -5, 0.0))
    d = loader.load_timeline("qt")
    assert len(d["y"]) == 5 + 10
    assert d["X"].shape == (15, 14)
    assert d["dates"][0] == np.datetime64("1969-12-31T23:59:55")
    assert np.all(np.diff(d["dates"]) > np.timedelta64(0, "s"))
    assert list(d["effort"][:2]) == [2.0, 2.0]


def test_linha_do_tempo_com_so_o_la(raw):
    _historico(raw, _commits(5, -5, 0.0))
    d = loader.load_timeline("qt", ["la"])
    assert d["X"].shape == (15, 1)
    # o esforco continua sendo la + ld
    assert d["effort"][-1] == 9 + 2


def test_data_dos_commits_de_teste(raw):
    # #55: o bootstrap por semana sorteia os commits de teste pela data
    d = loader.load_split("qt", "WP")
    assert list(d["dates_test"]) == [np.datetime64("1970-01-01T00:00:08"),
                                     np.datetime64("1970-01-01T00:00:09")]
    assert len(loader.load_split("qt", "CP")["dates_test"]) == 4
