import numpy as np
import pandas as pd
import pytest

from src.data import apachejit as aj

COLS = ["la", "ld", "nf", "nd", "ns", "ent", "ndev", "age", "nuc", "aexp", "arexp", "asexp"]


def _csv(path, rows):
    df = pd.DataFrame(rows)
    for i, c in enumerate(COLS):
        df[c] = df.get(c, float(i))
    df.to_csv(path, index=False)
    return path


@pytest.fixture
def csv(tmp_path):
    rows = []
    # datas fora de ordem, como no arquivo original
    for i, date in enumerate([50, 10, 40, 20, 30, 60, 90, 70, 80, 100]):
        rows.append({"commit_id": f"g{date}", "project": "apache/groovy", "buggy": i % 2 == 0,
                     "fix": i % 3 == 0, "year": 2010, "author_date": date, "la": date,
                     "ld": 1})
    for project, date, bug in [("apache/hadoop", 5, False), ("apache/hadoop-hdfs", 3, True),
                               ("apache/hadoop-mapreduce", 4, True), ("apache/hadoop", 1, False),
                               ("apache/hadoop", 2, False)]:
        rows.append({"commit_id": f"h{date}", "project": project, "buggy": bug, "fix": False,
                     "year": 2012, "author_date": date, "la": date, "ld": 0})
    return _csv(tmp_path / "apachejit_total.csv", rows)


def test_hadoop_vira_um_projeto_so_e_o_prefixo_sai(csv):
    assert aj.projects(csv) == ["groovy", "hadoop"]
    df = aj.load_all(csv)
    assert df[df["project"] == "hadoop"]["bug"].tolist() == [0, 0, 1, 1, 0]


def test_cada_projeto_fica_em_ordem_de_data(csv):
    d = aj.load_split("groovy", path=csv)
    assert list(d["ids_test"]) == ["g90", "g100"]
    # o treino tambem fica em ordem: o la e igual a data
    assert list(d["X_train"][:, aj.FEATURES_APACHE.index("la")]) == [10, 20, 30, 40, 50, 60, 70,
                                                                        80]


def test_divide_80_20(csv):
    d = aj.load_split("groovy", path=csv)
    assert len(d["y_train"]) == 8 and len(d["y_test"]) == 2


def test_colunas_renomeadas_e_sem_o_lt(csv):
    assert "lt" not in aj.FEATURES_APACHE and len(aj.FEATURES_APACHE) == 13
    df = aj.load_all(csv)
    assert {"entrophy", "exp", "rexp", "sexp"} <= set(df.columns)
    d = aj.load_split("groovy", path=csv)
    assert d["X_train"].shape[1] == 13
    assert d["X_train"][0, aj.FEATURES_APACHE.index("sexp")] == COLS.index("asexp")


def test_fix_e_rotulo_viram_inteiros(csv):
    d = aj.load_split("groovy", features=["fix"], path=csv)
    assert set(np.unique(d["X_train"])) <= {0.0, 1.0}
    assert d["y_train"].dtype.kind == "i"


def test_esforco_e_data_do_teste(csv):
    d = aj.load_split("groovy", path=csv)
    assert list(d["effort_test"]) == [91.0, 101.0]
    assert d["dates_test"][0] == np.datetime64("1970-01-01T00:01:30")


def test_lt_cenario_ou_projeto_invalidos_dao_erro(csv):
    with pytest.raises(ValueError, match="lt"):
        aj.load_split("groovy", features=["la", "lt"], path=csv)
    with pytest.raises(ValueError):
        aj.load_split("groovy", "CP", path=csv)
    with pytest.raises(ValueError):
        aj.load_split("hdfs", path=csv)
