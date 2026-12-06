import pandas as pd
import pytest

from src.data.loader import PROJECTS
from src.evaluation import balance_comparison as bc
from src.models.balance import BALANCES

# o SMOTE ganha F1 nos desbalanceados e nao muda nada nos equilibrados
EFEITO_F1 = {"nenhum": 0.0, "class_weight": 0.0, "smote": 0.05}


def _linha(model_name, project, setting, seed, balance):
    base = 0.7 + 0.001 * PROJECTS.index(project) + (0.0005 if setting == "CP" else 0)
    ganho = EFEITO_F1[balance] if project in bc.GROUPS["desbalanceados"] else 0.0
    return {"model": model_name, "project": project, "setting": setting, "seed": seed,
            "auc": base, "pr_auc": base - 0.3, "f1": base - 0.3 + ganho + seed / 1000,
            "mcc": base - 0.4 + ganho, "popt": base + 0.1, "recall_20": base - 0.1,
            "best_params": "{}"}


def _res(model_name="lightgbm", seeds=(0,)):
    return pd.DataFrame([{**_linha(model_name, p, s, seed, b), "balance": b}
                         for p in PROJECTS for s in bc.SETTINGS for seed in seeds
                         for b in BALANCES])


def test_grupos_cobrem_os_seis_projetos():
    projetos = sum(bc.GROUPS.values(), [])
    assert sorted(projetos) == sorted(PROJECTS)
    assert bc.group_of("gerrit") == "desbalanceados"
    assert bc.group_of("jdt") == "equilibrados"


def test_fora_do_padrao_do_compare(tmp_path):
    assert bc.output_path("lightgbm", tmp_path).name == "balanceamento_lightgbm.csv"


def test_roda_cada_opcao_e_pula_o_que_ja_rodou(tmp_path, monkeypatch):
    chamadas = []

    def fake_run_one(model_name, project, setting, seed, n_iter, balance):
        chamadas.append((balance, n_iter))
        return _linha(model_name, project, setting, seed, balance)

    monkeypatch.setattr(bc, "run_one", fake_run_one)
    bc.run(["lightgbm"], ["qt"], bc.SETTINGS, [0], BALANCES, metrics_dir=tmp_path)
    assert sorted(chamadas) == sorted((b, 20) for b in BALANCES for _ in bc.SETTINGS)
    df = pd.read_csv(tmp_path / "balanceamento_lightgbm.csv")
    assert sorted(df["balance"]) == sorted(BALANCES * 2)
    bc.run(["lightgbm"], ["qt"], bc.SETTINGS, [0, 1], BALANCES, metrics_dir=tmp_path)
    # so a seed 1 e nova
    assert len(chamadas) == 12
    assert len(pd.read_csv(tmp_path / "balanceamento_lightgbm.csv")) == 12


def test_resumo_separa_os_grupos():
    summ = bc.summarize(_res(seeds=(0, 2)))
    assert list(summ["grupo"].unique()) == ["desbalanceados", "equilibrados", "todos"]
    assert list(summ["balance"].unique()) == BALANCES
    f1 = summ.set_index(["grupo", "balance"])["f1"]
    assert f1["desbalanceados", "smote"] == pytest.approx(f1["desbalanceados", "nenhum"] + 0.05)
    assert f1["equilibrados", "smote"] == pytest.approx(f1["equilibrados", "nenhum"])
    # todos = media dos 12 pares, com 8 desbalanceados e 4 equilibrados
    assert f1["todos", "smote"] - f1["todos", "nenhum"] == pytest.approx(0.05 * 8 / 12)


def test_resumo_usa_a_media_das_seeds():
    summ = bc.summarize(_res(seeds=(0, 2))).set_index(["grupo", "balance"])
    um = bc.summarize(_res(seeds=(1,))).set_index(["grupo", "balance"])
    assert summ["f1"].to_dict() == pytest.approx(um["f1"].to_dict())


def test_compara_cada_opcao_com_nenhum_tratamento():
    res = pd.concat([_res("lightgbm"), _res("random_forest")])
    tests = bc.compare_to_none(res, "f1")
    assert len(tests) == 2 * 2 * 2
    n = tests.groupby("grupo")["n"].unique()
    assert list(n["todos"]) == [12] and list(n["desbalanceados"]) == [8]
    v = tests.set_index(["grupo", "model", "balance"])["verdict"]
    assert v["desbalanceados", "lightgbm", "smote"] == "supera"
    assert v["desbalanceados", "lightgbm", "class_weight"] == "empate"
    # nos 12 pares, o SMOTE ganha nos 8 desbalanceados e empata nos 4 equilibrados
    assert (tests[tests["balance"] == "smote"]["wins"] == 8).all()


def test_auc_igual_da_empate():
    tests = bc.compare_to_none(_res(), "auc")
    assert (tests["verdict"] == "empate").all()
    assert (tests["p_value"] == 1).all()


def test_main_roda_e_salva_as_tabelas(tmp_path, monkeypatch):
    monkeypatch.setattr(bc, "run_one",
                        lambda m, p, s, seed, n, balance: _linha(m, p, s, seed, balance))
    monkeypatch.setattr(bc, "METRICS_DIR", tmp_path)
    monkeypatch.setattr(bc, "SUMMARY", tmp_path / "resumo.csv")
    monkeypatch.setattr(bc, "TESTS", tmp_path / "testes.csv")
    monkeypatch.setattr("sys.argv", ["balance_comparison", "--models", "lightgbm"])
    bc.main()
    assert len(pd.read_csv(tmp_path / "balanceamento_lightgbm.csv")) == len(PROJECTS) * 2 * 3
    assert len(pd.read_csv(tmp_path / "resumo.csv")) == 3 * 3
    assert len(pd.read_csv(tmp_path / "testes.csv")) == len(bc.METRICS) * 2 * 2
