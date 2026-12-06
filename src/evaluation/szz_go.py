"""Rotulos do go com outras versoes do SZZ (#57): concordancia e efeito nos modelos

O projeto go do dataset junta o golang/go e os subrepositorios (x/tools, x/net, x/build...), que
usam o mesmo rastreador de issues. Por isso o script recebe a pasta com os clones de todos eles.

Passos:
1. commits de 2016 a 2020 de cada repositorio (correcoes ate 2020-12, como os autores)
2. dados das issues citadas, pelo GitHub (gh api graphql), com cache em data/processed
3. git blame em paralelo para as tres rotulagens de src/data/szz.py
4. concordancia de cada rotulagem com os rotulos originais, nos commits do WP do go
5. LApredict e LightGBM retreinados com cada rotulagem (WP, seeds 0 a 4, mesma busca da grade)

So entram os commits do WP que estao nos repositorios clonados. Pra comparacao ser justa, a
rotulagem original tambem e avaliada nesse mesmo subconjunto.

Uso: python -m src.evaluation.szz_go <pasta com os clones> --seeds 0 1 2 3 4
Saida: results/metrics/szz_go_concordancia.csv e results/metrics/szz_go_modelos.csv
"""
import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from src.data import szz
from src.data.loader import FEATURES, RAW, ROOT, _clean
from src.evaluation.compare import METRICS_DIR
from src.evaluation.run_experiment import run_one

LABELINGS = ["original", "b_todas", "b_bugs", "ag_bugs"]
NAMES = {"original": "original (autores)", "b_todas": "B-SZZ, qualquer #N",
         "b_bugs": "B-SZZ, só bugs", "ag_bugs": "SZZ refinado, só bugs"}
MODELS = ["lapredict", "lightgbm"]
SINCE, UNTIL = "2016-01-01", "2021-01-01"
# o blame nao precisa olhar antes disso: o WP do go comeca em 2016-01
BLAME_SINCE = "2015-06-01"
# correcao que mexe em muitos arquivos (ex.: vendoring) nao e uma correcao pontual
MAX_FILES = 100
RANGES_PER_CALL = 50
PROCESSED = ROOT / "data" / "processed"
ISSUES_CACHE = PROCESSED / "go_issues.json"
LABELS_CACHE = PROCESSED / "go_rotulos_szz.csv"
AGREEMENT = METRICS_DIR / "szz_go_concordancia.csv"
RESULTS = METRICS_DIR / "szz_go_modelos.csv"


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stdout


def repos(root):
    return sorted(p for p in Path(root).iterdir() if (p / ".git").exists())


def commits(repo):
    """Commits (sem merges) do ramo principal de 2016 a 2020: hash, data e mensagem."""
    out = git(repo, "log", "--no-merges", f"--since={SINCE}", f"--until={UNTIL}",
              "--format=%H%x00%ct%x00%B%x1e")
    rows = []
    for c in out.split("\x1e"):
        parts = c.strip("\n").split("\x00")
        if len(parts) == 3:
            rows.append({"repo": repo.name, "sha": parts[0], "date": int(parts[1]),
                         "msg": parts[2]})
    return rows


def fetch_issues(numbers, cache=ISSUES_CACHE, batch=50):
    """Titulo, estado, motivo do fechamento, data e rotulos das issues do golang/go."""
    data = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [n for n in sorted(numbers) if str(n) not in data]
    fields = ("... on Issue {number title state stateReason createdAt "
              "labels(first: 30) {nodes {name}}} ... on PullRequest {number}")
    for i in range(0, len(todo), batch):
        part = todo[i:i + batch]
        q = "{repository(owner: \"golang\", name: \"go\") {" + " ".join(
            f"i{n}: issueOrPullRequest(number: {n}) {{{fields}}}" for n in part) + "}}"
        out = subprocess.run(["gh", "api", "graphql", "-f", f"query={q}"], capture_output=True,
                             text=True, encoding="utf-8")
        repo = (json.loads(out.stdout or "{}").get("data") or {}).get("repository") or {}
        for n in part:
            node = repo.get(f"i{n}")
            if node and "title" in node:
                node["labels"] = [x["name"] for x in node["labels"]["nodes"]]
            data[str(n)] = node if node and "title" in node else None
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data))
        print(f"  issues: {min(i + batch, len(todo))}/{len(todo)}", flush=True)
    return {int(k): v for k, v in data.items()}


def blame_fix(repo_dir, sha, refined):
    """Commits apontados pelo blame das linhas removidas/alteradas na correcao `sha`."""
    diff = git(repo_dir, "show", "--no-color", "-U0", "--format=", "--no-renames", sha)
    lines = szz.select_lines(szz.removed_lines(diff), refined)
    if len(lines) > MAX_FILES:
        return set()
    found = set()
    for path, nums in lines.items():
        rs = szz.ranges(nums)
        # em lotes: muitos -L numa chamada passam do limite da linha de comando do Windows
        for i in range(0, len(rs), RANGES_PER_CALL):
            args = ["blame", "--porcelain", f"--since={BLAME_SINCE}"]
            if refined:
                args.append("-w")
            for a, b in rs[i:i + RANGES_PER_CALL]:
                args += ["-L", f"{a},{b}"]
            found |= szz.blamed_commits(git(repo_dir, *args, f"{sha}^", "--", path))
    return found


def safe_blame(repo_dir, sha, refined):
    """blame_fix que devolve None se o git falhar, pra uma correcao nao derrubar a rodada."""
    try:
        return blame_fix(repo_dir, sha, refined)
    except (OSError, subprocess.SubprocessError):
        return None


def fix_sets(cs, issues):
    """Commits de correcao de cada rotulagem, com a data da primeira issue de bug citada."""
    cs = cs.copy()
    cs["any"] = cs["msg"].map(szz.any_refs)
    cs["fixes"] = cs["msg"].map(szz.fix_refs)
    cs["bugs"] = cs["fixes"].map(lambda ns: [n for n in ns if szz.is_bug(issues.get(n))])
    cs["issue_date"] = cs["bugs"].map(lambda ns: min(
        (pd.Timestamp(issues[n]["createdAt"]).timestamp() for n in ns), default=np.nan))
    return {"b_todas": cs[cs["any"].map(len) > 0], "b_bugs": cs[cs["bugs"].map(len) > 0],
            "ag_bugs": cs[cs["bugs"].map(len) > 0]}


def run_blame(root, fixes, dates, workers=8):
    """Conjunto de commits que introduziram defeito em cada rotulagem."""
    root = Path(root)
    jobs = {}
    for name, fx in fixes.items():
        refined = name.startswith("ag")
        for r in fx.itertuples():
            jobs.setdefault((r.repo, r.sha, refined), []).append((name, r.issue_date))
    keys = list(jobs)
    with ThreadPoolExecutor(workers) as ex:
        found = list(ex.map(lambda k: safe_blame(root / k[0], k[1], k[2]), keys))
    failed = sum(f is None for f in found)
    if failed:
        print(f"  blame falhou em {failed} de {len(keys)} correções", flush=True)
    out = {name: set() for name in fixes}
    for k, shas in zip(keys, found):
        shas = shas or set()
        for name, issue_date in jobs[k]:
            if name.startswith("ag") and not np.isnan(issue_date):
                # o defeito relatado nao pode ter vindo de um commit feito depois do relato
                shas = {s for s in shas if dates.get(s, -np.inf) < issue_date}
            out[name] |= shas
    return out


def agreement(labels):
    """Concordancia de cada rotulagem com a original nos commits cobertos."""
    rows = []
    o = labels["original"]
    for name in LABELINGS:
        x = labels[name]
        rows.append({"rotulagem": name, "commits": len(x), "taxa_defeitos": x.mean(),
                     "kappa": cohen_kappa_score(o, x),
                     "concordancia": (o == x).mean(),
                     # dos defeitos originais, quantos continuam / dos novos, quantos eram
                     "originais_mantidos": (x[o == 1] == 1).mean(),
                     "novos_que_eram_originais": (o[x == 1] == 1).mean() if x.sum() else np.nan})
    return pd.DataFrame(rows)


def relabeled_split(labels, name):
    """load_split do WP do go com os rotulos de `name`, so nos commits cobertos."""
    def split(project, setting, features=FEATURES):
        df = pd.read_csv(RAW / "go" / "go_k_feature.csv")
        df = df[df["_id"].isin(labels.index)].copy()
        df["bug"] = labels.loc[df["_id"], name].to_numpy()
        cut = int(len(df) * 0.8)
        X_train, y_train, _ = _clean(df.iloc[:cut], features)
        X_test, y_test, ids = _clean(df.iloc[cut:], features)
        lines, _, _ = _clean(df.iloc[cut:], ["la", "ld"])
        return {"X_train": X_train, "y_train": y_train, "X_test": X_test, "y_test": y_test,
                "ids_test": ids, "effort_test": lines.sum(axis=1)}
    return split


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clones", help="pasta com os clones do golang/go e dos subrepositórios")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--n-iter", type=int, default=20)
    args = parser.parse_args()

    wp = pd.read_csv(RAW / "go" / "go_k_feature.csv")
    hist = pd.read_csv(RAW / "go" / "50k" / "go_k_feature.csv")
    dates = dict(zip(hist["_id"], hist["date"]))
    if LABELS_CACHE.exists():
        labels = pd.read_csv(LABELS_CACHE, index_col="_id")
    else:
        rs = repos(args.clones)
        known = set()
        for r in rs:
            known |= set(git(r, "rev-list", "--all").split())
        cs = pd.DataFrame([c for r in rs for c in commits(r)])
        print(f"{len(cs)} commits de 2016 a 2020 em {len(rs)} repositórios", flush=True)
        refs = {n for m in cs["msg"] for n in szz.any_refs(m)}
        issues = fetch_issues(refs)
        fixes = fix_sets(cs, issues)
        print({k: len(v) for k, v in fixes.items()}, flush=True)
        buggy = run_blame(args.clones, fixes, dates)
        covered = wp[wp["_id"].isin(known)]
        labels = pd.DataFrame({"original": covered["bug"].to_numpy()}, index=covered["_id"])
        labels.index.name = "_id"
        for name, shas in buggy.items():
            labels[name] = labels.index.isin(shas).astype(int)
        labels.to_csv(LABELS_CACHE)
    print(f"Commits do WP cobertos: {len(labels)} de {len(wp)}", flush=True)

    agr = agreement(labels)
    agr.to_csv(AGREEMENT, index=False)
    print(agr.round(3).to_string(index=False), flush=True)

    rows = []
    for name in LABELINGS:
        split = relabeled_split(labels, name)
        for model in MODELS:
            for seed in args.seeds:
                r = run_one(model, "go", "WP", seed, args.n_iter, split=split)
                rows.append({**r, "rotulagem": name})
                print(f"{name:9} {model:9} seed={seed} AUC={r['auc']:.4f} F1={r['f1']:.4f}",
                      flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS, index=False)
    summ = res.groupby(["rotulagem", "model"], sort=False)[["auc", "pr_auc", "f1", "mcc"]].mean()
    print(summ.round(3).to_string())
    print(f"\nSalvo em {AGREEMENT} e {RESULTS}")


if __name__ == "__main__":
    main()
