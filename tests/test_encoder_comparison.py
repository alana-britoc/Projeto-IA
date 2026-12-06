import pandas as pd
import pytest

from src.data.loader import PROJECTS
from src.evaluation import encoder_comparison as ec

# o one-hot ganha AUC em todo par, o ordinal empata e o target perde
EFEITO = {"kamei": 0.0, "ordinal": 0.0, "onehot": 0.02, "target": -0.02, "ciclico": 0.0}


def _linha(model_name, project, setting, seed, option):
    base = 0.7 + 0.001 * PROJECTS.index(project) + (0.0005 if setting == "CP" else 0)
    auc = base + EFEITO[option] + seed / 1000
    return {"model": model_name, "project": project, "setting": setting, "seed": seed,
            "auc": auc, "pr_auc": base - 0.3, "f1": base - 0.3, "mcc": base - 0.4,
            "popt": base + 0.1, "recall_20": base - 0.1, "best_params": "{}"}


def _res(model_name="lightgbm", seeds=(0,)):
    return pd.DataFrame([{**_linha(model_name, p, s, seed, o), "encoder": o}
                         for p in PROJECTS for s in ec.SETTINGS for seed in seeds
                         for o in ec.OPTIONS])


def test_opcoes_e_arquivo_fora_do_padrao_do_compare(tmp_path):
    assert ec.OPTIONS == ["kamei", "ordinal", "onehot", "target", "ciclico"]
    assert set(ec.NAMES) == set(ec.OPTIONS)
    assert ec.output_path("lr_jit", tmp_path).name == "encoders_lr_jit.csv"


def test_roda_cada_opcao_e_pula_o_que_ja_rodou(tmp_path, monkeypatch):
    chamadas = []

    def fake_run_one(model_name, project, setting, seed, n_iter, encoder):
        chamadas.append(encoder)
        return _linha(model_name, project, setting, seed, encoder or "kamei")

    monkeypatch.setattr(ec, "run_one", fake_run_one)
    ec.run(["lr_jit"], ["qt"], ec.SETTINGS, [0], ec.OPTIONS, metrics_dir=tmp_path)
    # o so Kamei roda sem encoder
    assert sorted(chamadas, key=str) == sorted([None, *ec.ENCODERS] * 2, key=str)
    df = pd.read_csv(tmp_path / "encoders_lr_jit.csv")
    assert sorted(df["encoder"]) == sorted(ec.OPTIONS * 2)
    ec.run(["lr_jit"], ["qt"], ec.SETTINGS, [0, 1], ec.OPTIONS, metrics_dir=tmp_path)
    assert len(chamadas) == 20
    assert len(pd.read_csv(tmp_path / "encoders_lr_jit.csv")) == 20


def test_resumo_usa_a_media_das_seeds_e_compara_com_kamei():
    summ = ec.summarize(pd.concat([_res("lr_jit", (0, 2)), _res("lightgbm", (0, 2))]))
    assert list(summ["model"].unique()) == ec.MODELS
    assert list(summ["encoder"].unique()) == ec.OPTIONS
    s = summ.set_index(["model", "encoder"])
    assert s.loc[("lightgbm", "onehot"), "auc_vs_kamei"] == pytest.approx(0.02)
    assert s.loc[("lightgbm", "kamei"), "auc_vs_kamei"] == 0
    um = ec.summarize(_res("lightgbm", (1,))).set_index("encoder")["auc"]
    assert s.loc["lightgbm", "auc"].to_dict() == pytest.approx(um.to_dict())


def test_compara_cada_encoder_com_kamei():
    tests = ec.compare_to_kamei(pd.concat([_res("lightgbm"), _res("lr_jit")]), "auc")
    assert len(tests) == 2 * 4
    assert (tests["n"] == 12).all()
    v = tests[tests["model"] == "lightgbm"].set_index("encoder")["verdict"]
    assert v.to_dict() == {"ordinal": "empate", "onehot": "supera", "target": "perde",
                           "ciclico": "empate"}


def test_main_roda_e_salva_as_tabelas(tmp_path, monkeypatch):
    monkeypatch.setattr(ec, "run_one", lambda m, p, s, seed, n, encoder:
                        _linha(m, p, s, seed, encoder or "kamei"))
    monkeypatch.setattr(ec, "METRICS_DIR", tmp_path)
    monkeypatch.setattr(ec, "SUMMARY", tmp_path / "resumo.csv")
    monkeypatch.setattr(ec, "TESTS", tmp_path / "testes.csv")
    monkeypatch.setattr(ec.plots, "FIGURES_DIR", tmp_path)
    monkeypatch.setattr(ec, "DAYS_FILE", tmp_path / "dias.csv")
    monkeypatch.setattr(ec, "RAW", _raw(tmp_path))
    monkeypatch.setattr("sys.argv", ["encoder_comparison", "--models", "lightgbm"])
    ec.main()
    assert len(pd.read_csv(tmp_path / "encoders_lightgbm.csv")) == len(PROJECTS) * 2 * 5
    assert len(pd.read_csv(tmp_path / "resumo.csv")) == 5
    assert len(pd.read_csv(tmp_path / "testes.csv")) == len(ec.METRICS) * 4
    assert (tmp_path / "encoders.png").exists()
    assert len(pd.read_csv(tmp_path / "dias.csv")) == len(PROJECTS)


def _raw(tmp_path):
    # 14 commits por projeto: dois por dia, de segunda 01/01/2024 a domingo 14/01, em UTC.
    # so os de sexta tem defeito
    datas = [1704067200 + 86400 * i for i in range(14)]
    for p in PROJECTS:
        (tmp_path / "raw" / p).mkdir(parents=True)
        pd.DataFrame({"date": datas, "bug": [int(i % 7 == 4) for i in range(14)]}).to_csv(
            tmp_path / "raw" / p / f"{p}_k_feature.csv", index=False)
    return tmp_path / "raw"


def test_defeitos_por_dia(tmp_path, monkeypatch):
    monkeypatch.setattr(ec, "RAW", _raw(tmp_path))
    dias = ec.defects_by_day(["qt"]).set_index("project")
    assert dias.loc["qt", "sex"] == 1
    assert dias.loc["qt", ["seg", "ter", "qua", "qui", "sáb", "dom"]].sum() == 0
    assert dias.loc["qt", "todos"] == pytest.approx(2 / 14)
