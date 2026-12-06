"""Rotulos do go com outras versoes do SZZ (#57)

O SZZ tem dois passos: (1) achar os commits que corrigem um defeito e (2) usar o git blame nas
linhas que a correcao removeu ou alterou para achar quem introduziu o defeito. No codigo dos
autores (Data_Extraction/git_base/issues_handler.py, get_go_issues), o passo 1 do go aceita
qualquer #N da mensagem com N de 0 a 49.999 como correcao, sem conferir se a issue e um bug.

Aqui o SZZ e implementado direto com o git, em tres rotulagens:

- b_todas: B-SZZ (blame simples) com qualquer #N da mensagem, como os autores. Serve pra validar
  esta implementacao contra os rotulos originais.
- b_bugs: B-SZZ so com as correcoes de bug: mensagem com "Fixes #N" (a convencao do go para
  fechar a issue) e a issue fechada como resolvida, sem ser proposta, pedido de feature, duvida
  ou documentacao.
- ag_bugs: as mesmas correcoes, com os filtros do AG-SZZ e do SZZ "developer-aware": ignora
  mudancas so de espaco (blame -w), linhas em branco ou so de comentario e arquivos de teste, e
  descarta candidatos posteriores a abertura da issue (nao podem ter causado o defeito relatado).
"""
import re

# rotulos do go que indicam que a issue nao e um defeito
NOT_BUG_LABELS = {"FeatureRequest", "Documentation", "Question", "Proposal", "Proposal-Accepted",
                  "Proposal-Hold", "Proposal-FinalCommentPeriod", "LanguageProposal",
                  "LibraryProposal", "ToolProposal", "TelemetryProposal", "Telemetry-Proposal",
                  "Proposal-Crypto", "Proposal-Security"}
MAX_ISSUE = 50_000
ANY_REF = re.compile(r"#(\d+)\b")
FIXES = re.compile(r"\b(?:fixes|fix|fixed|closes)\s+(?:golang/go)?#(\d+)\b", re.IGNORECASE)
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@")
SHA = re.compile(r"^([0-9a-f]{40}) \d+ \d+")


def any_refs(message):
    """Todo #N com N < 50.000, como no codigo dos autores."""
    return sorted({int(n) for n in ANY_REF.findall(message) if 0 < int(n) < MAX_ISSUE})


def fix_refs(message):
    """So os "Fixes #N" (e variacoes), que fecham a issue no go."""
    return sorted({int(n) for n in FIXES.findall(message) if 0 < int(n) < MAX_ISSUE})


def is_bug(issue):
    """issue: dict com state, stateReason, title e labels (lista de nomes)."""
    if issue is None or issue.get("state") != "CLOSED":
        return False
    if issue.get("stateReason") not in (None, "COMPLETED"):
        return False
    if set(issue.get("labels", [])) & NOT_BUG_LABELS:
        return False
    title = issue.get("title", "").lower()
    return not title.startswith(("proposal:", "spec: proposal", "doc:"))


def removed_lines(diff):
    """Linhas removidas ou alteradas de cada arquivo, na versao anterior a correcao.

    diff: saida do git show -U0. Retorna {arquivo: [(linha, texto), ...]}. Arquivo novo
    (sem versao anterior) nao entra.
    """
    out = {}
    path, line = None, 0
    for raw in diff.splitlines():
        if raw.startswith("--- "):
            path = None if raw == "--- /dev/null" else raw[6:] if raw.startswith("--- a/") else None
        elif raw.startswith("+++ "):
            continue
        elif raw.startswith("@@"):
            m = HUNK.match(raw)
            line = int(m.group(1)) if m else 0
        elif path and raw.startswith("-"):
            out.setdefault(path, []).append((line, raw[1:]))
            line += 1
    return out


def is_test_file(path):
    return path.endswith("_test.go") or "/testdata/" in f"/{path}"


def is_cosmetic(text):
    """Linha em branco ou so de comentario, ignorada pelo AG-SZZ."""
    s = text.strip()
    return s == "" or s.startswith(("//", "/*", "*/", "*"))


def select_lines(removed, refined):
    """Linhas que vao pro blame. refined (AG): so .go fora de teste e sem linhas cosmeticas."""
    out = {}
    for path, lines in removed.items():
        if refined and (not path.endswith(".go") or is_test_file(path)):
            continue
        keep = [n for n, text in lines if not (refined and is_cosmetic(text))]
        if keep:
            out[path] = keep
    return out


def ranges(lines):
    """Agrupa numeros de linha em intervalos (inicio, fim) pro git blame -L."""
    out = []
    for n in sorted(set(lines)):
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return [tuple(r) for r in out]


def blamed_commits(porcelain):
    """Commits que aparecem na saida do git blame --porcelain, sem os de fronteira."""
    shas, boundary, current = set(), set(), None
    for raw in porcelain.splitlines():
        m = SHA.match(raw)
        if m:
            current = m.group(1)
            shas.add(current)
        elif raw == "boundary" and current:
            boundary.add(current)
    return shas - boundary
