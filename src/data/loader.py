"""Carrega as 14 features de Kamei com o mesmo split do artigo-base (ISSTA'21).

- WP (within-project): raw/<p>/<p>_k_feature.csv, primeiros 80% treino, últimos 20% teste
  (mesma regra de JIT_Baseline/prepare_data.py; o CSV já está em ordem cronológica).
- CP (cross-project): raw/<p>/cross/k_train.csv (outros 5 projetos) e k_test.csv.
- CP_crono (#24): o mesmo teste do CP, mas o treino so tem os commits de k_train.csv com
  data anterior ao primeiro commit de teste. No CP do artigo parte do treino e mais recente
  que o teste, o que nao seria possivel num uso real.

As features de tempo (#50) sao opcionais: e so pedir weekday e hour junto com as de Kamei.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

PROJECTS = ["qt", "openstack", "jdt", "platform", "gerrit", "go"]
FEATURES = ["ns", "nd", "nf", "entrophy", "la", "ld", "lt", "fix",
            "ndev", "age", "nuc", "exp", "rexp", "sexp"]
SETTINGS = ["WP", "CP", "CP_crono"]
TIME_FEATURES = ["weekday", "hour"]
# o __ e igual ao bug em todas as linhas, entao vazaria o rotulo
LABEL = {"bug", "__"}


def with_time(df):
    """Dia da semana (0 = segunda) e hora do commit. O date e UTC, nao a hora local do autor."""
    t = pd.to_datetime(df["date"], unit="s", utc=True)
    return df.assign(weekday=t.dt.day_of_week, hour=t.dt.hour)


def _clean(df, features):
    """Mesmo pré-processamento do original: bool -> int, NaN -> média do próprio arquivo."""
    if LABEL & set(features):
        raise ValueError(f"{', '.join(sorted(LABEL & set(features)))} é o rótulo, não feature")
    if set(TIME_FEATURES) & set(features):
        df = with_time(df)
    X = df[features].replace({True: 1, False: 0}).astype(float)
    X = X.fillna(X.mean())
    y = (df["bug"].astype(int) > 0).astype(int).to_numpy()
    return X.to_numpy(), y, df["_id"].to_numpy()


def load_split(project, setting="WP", features=FEATURES):
    """Retorna dict com X_train, y_train, X_test, y_test, ids_test, effort_test e dates_test.

    effort_test = la + ld de cada commit de teste (#25), usado nas metricas de esforco. Vem do
    CSV, entao existe mesmo quando o modelo nao usa essas features.
    """
    if setting == "WP":
        df = pd.read_csv(RAW / project / f"{project}_k_feature.csv")
        cut = int(len(df) * 0.8)
        train, test = df.iloc[:cut], df.iloc[cut:]
    elif setting in ("CP", "CP_crono"):
        train = pd.read_csv(RAW / project / "cross" / "k_train.csv")
        test = pd.read_csv(RAW / project / "cross" / "k_test.csv")
        if setting == "CP_crono":
            # o k_train.csv ja vem em ordem de data, entao os 20% finais do treino (validacao
            # do limiar no run_one) continuam sendo os commits mais recentes
            train = train[train["date"] < test["date"].min()]
    else:
        raise ValueError(f"setting inválido: {setting}")

    X_train, y_train, _ = _clean(train, features)
    X_test, y_test, ids_test = _clean(test, features)
    lines, _, _ = _clean(test, ["la", "ld"])
    # data de cada commit de teste (#55), pro bootstrap por semana
    dates = pd.to_datetime(test["date"], unit="s", utc=True).dt.tz_localize(None).to_numpy()
    return {"X_train": X_train, "y_train": y_train,
            "X_test": X_test, "y_test": y_test, "ids_test": ids_test,
            "effort_test": lines.sum(axis=1), "dates_test": dates}


def load_timeline(project, features=FEATURES):
    """Historico completo desde 2011 (#54), em ordem de data, pra cortar em janelas de tempo.

    Retorna X, y, a data de cada commit (UTC) e o esforco (la + ld) pras metricas de esforco.
    """
    df = pd.read_csv(RAW / project / "50k" / f"{project}_k_feature.csv")
    X, y, _ = _clean(df, features)
    lines, _, _ = _clean(df, ["la", "ld"])
    dates = pd.to_datetime(df["date"], unit="s", utc=True).dt.tz_localize(None).to_numpy()
    return {"X": X, "y": y, "dates": dates, "effort": lines.sum(axis=1)}


def load_history(project, features=FEATURES):
    """Treino com todo o historico desde 2011 (#53) e o mesmo teste do WP."""
    wp = load_split(project, "WP", features)
    # as pastas 10k a 50k tem o mesmo csv
    full = pd.read_csv(RAW / project / "50k" / f"{project}_k_feature.csv")
    n_test = len(wp["y_test"])
    if list(full["_id"].iloc[-n_test:]) != list(wp["ids_test"]):
        raise ValueError(f"o histórico de {project} não termina no teste do WP")
    X_train, y_train, _ = _clean(full.iloc[:-n_test], features)
    return {"X_train": X_train, "y_train": y_train, "X_test": wp["X_test"],
            "y_test": wp["y_test"], "n_wp_train": len(wp["y_train"])}
