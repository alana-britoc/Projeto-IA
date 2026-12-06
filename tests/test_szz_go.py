import subprocess

import numpy as np
import pandas as pd
import pytest

from src.evaluation import szz_go as sg


def _git(repo, *args, env=None):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """Repositorio com um commit que introduz um defeito e outro que corrige."""
    r = tmp_path / "go"
    r.mkdir()
    _git(r, "init", "-q")
    _git(r, "config", "user.email", "t@t")
    _git(r, "config", "user.name", "t")
    monkeypatch.setenv("GIT_AUTHOR_DATE", "2016-02-01T12:00:00")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2016-02-01T12:00:00")
    (r / "a.go").write_text("package a\n\nfunc f() int {\n\treturn 1\n}\n")
    _git(r, "add", ".")
    _git(r, "commit", "-q", "-m", "a: add f")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2016-03-01T12:00:00")
    (r / "a.go").write_text("package a\n\nfunc f() int {\n\treturn 2 // errado\n}\n")
    _git(r, "commit", "-q", "-am", "a: change f")
    monkeypatch.setenv("GIT_COMMITTER_DATE", "2016-04-01T12:00:00")
    (r / "a.go").write_text("package a\n\nfunc f() int {\n\treturn 1\n}\n")
    _git(r, "commit", "-q", "-am", "a: fix f\n\nFixes #10\nUpdates #11")
    return r


def _shas(repo):
    out = subprocess.run(["git", "-C", str(repo), "log", "--format=%H"], capture_output=True,
                         text=True).stdout.split()
    return out[::-1]


def test_commits_lidos_do_repositorio(repo):
    cs = sg.commits(repo)
    assert len(cs) == 3
    assert cs[0]["msg"].startswith("a: fix f") and cs[0]["repo"] == "go"


def test_blame_aponta_quem_introduziu(repo):
    add, change, fix = _shas(repo)
    assert sg.blame_fix(repo, fix, refined=False) == {change}
    assert sg.blame_fix(repo, fix, refined=True) == {change}


ISSUES = {10: {"state": "CLOSED", "stateReason": "COMPLETED", "title": "a: f errado",
               "createdAt": "2016-03-15T00:00:00Z", "labels": []},
          11: {"state": "CLOSED", "stateReason": "COMPLETED", "title": "proposal: g",
               "createdAt": "2016-01-01T00:00:00Z", "labels": []}}


def _cs():
    return pd.DataFrame([{"repo": "go", "sha": "f1", "date": 0, "msg": "x\n\nFixes #10"},
                         {"repo": "go", "sha": "f2", "date": 0, "msg": "y\n\nUpdates #11"},
                         {"repo": "go", "sha": "f3", "date": 0, "msg": "z\n\nFixes #11"},
                         {"repo": "go", "sha": "f4", "date": 0, "msg": "sem referência"}])


def test_conjuntos_de_correcoes():
    fx = sg.fix_sets(_cs(), ISSUES)
    assert list(fx["b_todas"]["sha"]) == ["f1", "f2", "f3"]
    # f3 fecha uma proposta, que nao e defeito
    assert list(fx["b_bugs"]["sha"]) == ["f1"]
    assert fx["ag_bugs"]["issue_date"].iloc[0] == pd.Timestamp("2016-03-15", tz="UTC").timestamp()


def test_refinado_descarta_candidato_posterior_a_issue(monkeypatch):
    fixes = sg.fix_sets(_cs(), ISSUES)
    monkeypatch.setattr(sg, "blame_fix", lambda root, sha, refined: {"antes", "depois"})
    issue = pd.Timestamp("2016-03-15", tz="UTC").timestamp()
    dates = {"antes": issue - 10, "depois": issue + 10}
    out = sg.run_blame("raiz", fixes, dates, workers=2)
    assert out["b_bugs"] == {"antes", "depois"}
    assert out["ag_bugs"] == {"antes"}


def test_concordancia():
    labels = pd.DataFrame({"original": [1, 1, 0, 0], "b_todas": [1, 1, 0, 0],
                           "b_bugs": [1, 0, 0, 0], "ag_bugs": [0, 0, 1, 0]})
    a = sg.agreement(labels).set_index("rotulagem")
    assert a.loc["b_todas", "kappa"] == 1.0
    assert a.loc["b_bugs", "originais_mantidos"] == 0.5
    assert a.loc["b_bugs", "novos_que_eram_originais"] == 1.0
    assert a.loc["ag_bugs", "concordancia"] == 0.25


def test_split_com_rotulos_novos(tmp_path, monkeypatch):
    (tmp_path / "go").mkdir()
    df = pd.DataFrame({f: 1.0 for f in sg.FEATURES}, index=range(10))
    df["_id"] = [f"c{i}" for i in range(10)]
    df["date"] = range(10)
    df["bug"] = 0
    df.to_csv(tmp_path / "go" / "go_k_feature.csv", index=False)
    monkeypatch.setattr(sg, "RAW", tmp_path)
    # c0 nao esta coberto
    labels = pd.DataFrame({"novo": [1, 0, 1, 0, 1, 0, 1, 0, 1]},
                          index=pd.Index([f"c{i}" for i in range(1, 10)], name="_id"))
    d = sg.relabeled_split(labels, "novo")("go", "WP", ["la"])
    assert len(d["y_train"]) == 7 and len(d["y_test"]) == 2
    assert d["y_train"].tolist() == [1, 0, 1, 0, 1, 0, 1]
    assert list(d["ids_test"]) == ["c8", "c9"]
    assert np.all(d["effort_test"] == 2.0)


def test_blame_divide_os_intervalos_em_lotes(monkeypatch, repo):
    chamadas = []
    original = sg.git

    def git_espiao(r, *args):
        if args and args[0] == "blame":
            chamadas.append(sum(a == "-L" for a in args))
        return original(r, *args)

    monkeypatch.setattr(sg, "git", git_espiao)
    monkeypatch.setattr(sg, "RANGES_PER_CALL", 1)
    monkeypatch.setattr(sg.szz, "ranges", lambda nums: [(4, 4), (4, 4), (4, 4)])
    fix = _shas(repo)[-1]
    assert sg.blame_fix(repo, fix, refined=False) == {_shas(repo)[1]}
    assert chamadas == [1, 1, 1]


def test_falha_do_git_nao_derruba_a_rodada(monkeypatch):
    def quebra(*a):
        raise OSError("linha de comando muito grande")

    monkeypatch.setattr(sg, "blame_fix", quebra)
    assert sg.safe_blame("r", "x", False) is None
    fixes = sg.fix_sets(_cs(), ISSUES)
    out = sg.run_blame("raiz", fixes, {}, workers=2)
    assert all(v == set() for v in out.values())
