import pandas as pd
import pytest

from src.data.loader import PROJECTS
from src.evaluation import search_comparison as sc

# auc no teste de cada busca, somada a um valor que muda por par
EFEITO = {"random": 0.0, "grid": -0.05, "ga": 0.0, "pso": 0.05}
TEMPO = {"random": 10.0, "grid": 10.0, "ga": 20.0, "pso": 30.0}


def _linha(model_name, project, setting, seed, search):
    base = 0.7 + 0.001 * PROJECTS.index(project) + (0.0005 if setting == "CP" else 0)
    return {"model": model_name, "project": project, "setting": setting, "seed": seed,
            "cv_auc": base + EFEITO[search], "auc": base + EFEITO[search],
            "tune_s": TEMPO[search], "best_params": "{}"}


def _res(model_name="lightgbm"):
    return pd.DataFrame([{**_linha(model_name, p, s, 0, b), "search": b}
                         for p in PROJECTS for s in sc.SETTINGS for b in sc.SEARCHES])


def test_modelos_com_grade_e_orcamento_igual():
    assert sc.MODELS == ["random_forest", "lightgbm"]
    assert all(sc.budget(m) == 48 for m in sc.MODELS)


def test_roda_cada_busca_e_pula_o_que_ja_rodou(tmp_path, monkeypatch):
    chamadas = []

    def fake_run_one(model_name, project, setting, seed, n_iter, search):
        chamadas.append((search, n_iter))
        return _linha(model_name, project, setting, seed, search)

    monkeypatch.setattr(sc, "run_one", fake_run_one)
    sc.run(["lightgbm"], ["qt"], sc.SETTINGS, [0], sc.SEARCHES, metrics_dir=tmp_path)
    assert sorted(chamadas) == sorted((b, 48) for b in sc.SEARCHES for _ in sc.SETTINGS)
    df = pd.read_csv(tmp_path / "buscas_lightgbm.csv")
    assert sorted(df["search"]) == sorted(sc.SEARCHES * 2)
    sc.run(["lightgbm"], ["qt"], sc.SETTINGS, [0, 1], sc.SEARCHES, metrics_dir=tmp_path)
    # so a seed 1 e nova
    assert len(chamadas) == 16
    assert len(pd.read_csv(tmp_path / "buscas_lightgbm.csv")) == 16


def test_resumo_com_o_tempo_relativo_a_aleatoria():
    summ = sc.summarize(_res()).set_index("search")
    assert summ.loc["random", "tempo_vs_aleatoria"] == 1
    assert summ.loc["pso", "tempo_vs_aleatoria"] == 3
    assert summ.loc["grid", "auc"] == pytest.approx(summ.loc["random", "auc"] - 0.05)


def test_tempo_relativo_e_a_media_por_par():
    # par lento nao domina: 2x num par e 1x no outro da 1,5x
    res = _res()
    res = res[res["project"].isin(["qt", "go"]) & (res["setting"] == "WP")].copy()
    res.loc[res["project"] == "go", "tune_s"] = 100.0
    res.loc[(res["project"] == "qt") & (res["search"] == "random"), "tune_s"] = 10.0
    res.loc[(res["project"] == "qt") & (res["search"] == "pso"), "tune_s"] = 20.0
    summ = sc.summarize(res).set_index("search")
    assert summ.loc["pso", "tempo_vs_aleatoria"] == pytest.approx(1.5)


def test_compara_cada_busca_com_a_aleatoria():
    res = pd.concat([_res("lightgbm"), _res("random_forest")])
    tests = sc.compare_to_random(res, "auc")
    assert len(tests) == 2 * 3
    assert (tests["n"] == 12).all()
    v = tests[tests["model"] == "lightgbm"].set_index("search")["verdict"]
    assert v.to_dict() == {"grid": "perde", "ga": "empate", "pso": "supera"}


def test_main_roda_e_salva_tabelas_e_grafico(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "run_one", lambda m, p, s, seed, n, b: _linha(m, p, s, seed, b))
    monkeypatch.setattr(sc, "METRICS_DIR", tmp_path)
    monkeypatch.setattr(sc, "SUMMARY", tmp_path / "resumo.csv")
    monkeypatch.setattr(sc, "TESTS", tmp_path / "testes.csv")
    monkeypatch.setattr(sc.plots, "FIGURES_DIR", tmp_path)
    monkeypatch.setattr("sys.argv", ["search_comparison", "--models", "lightgbm"])
    sc.main()
    assert len(pd.read_csv(tmp_path / "buscas_lightgbm.csv")) == len(PROJECTS) * 2 * 4
    assert len(pd.read_csv(tmp_path / "resumo.csv")) == 4
    assert len(pd.read_csv(tmp_path / "testes.csv")) == 2 * 3
    assert (tmp_path / "buscas.png").exists()
