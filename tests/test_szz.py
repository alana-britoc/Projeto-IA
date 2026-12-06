from src.data import szz

DIFF = """diff --git a/src/a.go b/src/a.go
index 1..2 100644
--- a/src/a.go
+++ b/src/a.go
@@ -10,2 +10,1 @@ func f() {
-	x := 1
-	// comentario
+	x := 2
@@ -20 +19,0 @@
-
diff --git a/src/a_test.go b/src/a_test.go
--- a/src/a_test.go
+++ b/src/a_test.go
@@ -5 +5 @@
-	t.Fatal()
+	t.Error()
diff --git a/src/novo.go b/src/novo.go
new file mode 100644
--- /dev/null
+++ b/src/novo.go
@@ -0,0 +1 @@
+package novo
diff --git a/doc/x.md b/doc/x.md
--- a/doc/x.md
+++ b/doc/x.md
@@ -3 +3 @@
-texto
+texto novo
"""

BLAME = """aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa 10 10 1
author X
filename src/a.go
\tx := 1
bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb 11 11 1
boundary
filename src/a.go
\t// comentario
aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa 20 20
\t
"""


def test_referencias_como_os_autores_e_so_as_correcoes():
    msg = "runtime: fix leak\n\nUpdates #123. See #99999 and CL 4567.\nFixes #456\nFixes golang/go#789"
    assert szz.any_refs(msg) == [123, 456, 789]
    assert szz.fix_refs(msg) == [456, 789]
    assert szz.fix_refs("cmd/go: Fix #12, closes #13") == [12, 13]


def test_issue_de_bug():
    base = {"state": "CLOSED", "stateReason": "COMPLETED", "title": "net/http: panic",
            "labels": ["FrozenDueToAge", "NeedsFix"]}
    assert szz.is_bug(base)
    assert not szz.is_bug({**base, "state": "OPEN"})
    assert not szz.is_bug({**base, "stateReason": "NOT_PLANNED"})
    assert not szz.is_bug({**base, "labels": ["FeatureRequest"]})
    assert not szz.is_bug({**base, "title": "proposal: add generics"})
    assert not szz.is_bug(None)
    # issues antigas nao tem stateReason
    assert szz.is_bug({**base, "stateReason": None})


def test_linhas_removidas_na_versao_anterior():
    r = szz.removed_lines(DIFF)
    assert r["src/a.go"] == [(10, "\tx := 1"), (11, "\t// comentario"), (20, "")]
    assert r["src/a_test.go"] == [(5, "\tt.Fatal()")]
    assert "src/novo.go" not in r
    assert r["doc/x.md"] == [(3, "texto")]


def test_b_szz_usa_tudo_e_o_refinado_filtra():
    r = szz.removed_lines(DIFF)
    assert szz.select_lines(r, refined=False) == {"src/a.go": [10, 11, 20],
                                                  "src/a_test.go": [5], "doc/x.md": [3]}
    assert szz.select_lines(r, refined=True) == {"src/a.go": [10]}


def test_intervalos_do_blame():
    assert szz.ranges([10, 11, 20, 12, 30, 31]) == [(10, 12), (20, 20), (30, 31)]


def test_commits_do_blame_sem_fronteira():
    assert szz.blamed_commits(BLAME) == {"a" * 40}


def test_linha_cosmetica():
    assert szz.is_cosmetic("   ") and szz.is_cosmetic("\t// x") and szz.is_cosmetic(" * doc")
    assert not szz.is_cosmetic("x := 1 // comentario no fim")
