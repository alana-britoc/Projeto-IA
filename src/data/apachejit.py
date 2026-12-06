"""ApacheJIT (Keshavarz e Nagappan, MSR 2022), pra testar se o resultado generaliza (#56)

106.674 commits de projetos Apache em Java, CC BY 4.0: https://doi.org/10.5281/zenodo.5907001
Usa o apachejit_total.csv (o apachejit_train.csv vem balanceado) com a nossa divisao: em cada
projeto, os 80% mais antigos pra treino e os 20% mais recentes pra teste.

- Tem 13 das 14 features de Kamei, so falta o lt. Os nomes mudam: ent, aexp, arexp e asexp.
- O CSV nao esta em ordem de data, entao cada projeto e ordenado pelo author_date.
- Os rotulos vem do SZZ do PyDriller, com as correcoes achadas pelas chaves do Jira.
- Hadoop: depois da unificacao dos repositorios (2012), os commits limpos ficam em
  apache/hadoop (0% de defeitos) e os com defeito em apache/hadoop-hdfs e
  apache/hadoop-mapreduce (76% e 63%). Separados nao fazem sentido, entao viram um projeto so.
"""
import pandas as pd

from src.data.loader import FEATURES, RAW

PATH = RAW / "apachejit" / "apachejit_total.csv"
RENAME = {"ent": "entrophy", "aexp": "exp", "arexp": "rexp", "asexp": "sexp"}
FEATURES_APACHE = [f for f in FEATURES if f != "lt"]
HADOOP = {"apache/hadoop": "hadoop", "apache/hadoop-hdfs": "hadoop",
          "apache/hadoop-mapreduce": "hadoop"}


def load_all(path=PATH):
    df = pd.read_csv(path).rename(columns=RENAME)
    df["project"] = df["project"].map(lambda p: HADOOP.get(p, p.removeprefix("apache/")))
    df["bug"] = df["buggy"].astype(int)
    df["fix"] = df["fix"].astype(int)
    # mergesort e estavel: commits com a mesma data mantem a ordem do arquivo
    return df.sort_values(["project", "author_date"], kind="mergesort").reset_index(drop=True)


def projects(path=PATH):
    return sorted(load_all(path)["project"].unique())


def load_split(project, setting="WP", features=FEATURES_APACHE, path=PATH):
    """Mesmo formato do loader.load_split, so com o WP (80% mais antigos e 20% mais recentes)."""
    if setting != "WP":
        raise ValueError("o ApacheJIT só tem o cenário WP")
    missing = set(features) - set(FEATURES_APACHE)
    if missing:
        raise ValueError(f"o ApacheJIT não tem {', '.join(sorted(missing))}")
    df = load_all(path)
    df = df[df["project"] == project]
    if df.empty:
        raise ValueError(f"projeto desconhecido no ApacheJIT: {project}")
    cut = int(len(df) * 0.8)
    train, test = df.iloc[:cut], df.iloc[cut:]
    dates = pd.to_datetime(test["author_date"], unit="s").to_numpy()
    return {"X_train": train[features].to_numpy(float), "y_train": train["bug"].to_numpy(),
            "X_test": test[features].to_numpy(float), "y_test": test["bug"].to_numpy(),
            "ids_test": test["commit_id"].to_numpy(),
            "effort_test": (test["la"] + test["ld"]).to_numpy(float), "dates_test": dates}
