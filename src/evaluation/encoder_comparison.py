"""Features de tempo (dia da semana e hora do commit) com quatro encoders no LightGBM e no LR-JIT (#50)

"kamei" e o modelo so com as 14 features de Kamei, e cada encoder acrescenta dia e hora. Cada
rodada e um run_one: mesma busca (20 combinacoes), mesmo limiar e mesmo teste do run_experiment.
E um experimento a parte, os resultados principais continuam so com as features de Kamei.

Uso: python -m src.evaluation.encoder_comparison --seeds 0 1 2 3 4
"""
import argparse

import pandas as pd

from src.data.loader import PROJECTS, RAW, with_time
from src.evaluation import plots
from src.evaluation.compare import METRICS_DIR, verdict
from src.evaluation.metrics import METRIC_NAMES
from src.evaluation.run_experiment import run_one, save
from src.evaluation.stats import holm, paired_test
from src.models.encoders import ENCODERS

MODELS = ["lightgbm", "lr_jit"]
SETTINGS = ["WP", "CP"]
OPTIONS = ["kamei"] + ENCODERS
NAMES = {"kamei": "só Kamei", "ordinal": "ordinal", "onehot": "one-hot",
         "target": "target encoding", "ciclico": "seno/cosseno"}
METRICS = list(METRIC_NAMES)
KEYS = ["model", "project", "setting", "seed", "encoder"]
SUMMARY = METRICS_DIR / "resumo_encoders.csv"
TESTS = METRICS_DIR / "testes_encoders.csv"
DAYS_FILE = METRICS_DIR / "defeitos_por_dia.csv"
DAYS = ["seg", "ter", "qua", "qui", "sex", "sáb", "dom"]


def output_path(model_name, metrics_dir=METRICS_DIR):
    # fora do padrao experimentos_*.csv pro compare.py nao achar que e um modelo
    return metrics_dir / f"encoders_{model_name}.csv"


def done(path):
    if not path.exists():
        return set()
    return set(pd.read_csv(path)[KEYS].itertuples(index=False, name=None))


def run(models, projects, settings, seeds, options, n_iter=20, metrics_dir=METRICS_DIR):
    for model_name in models:
        path = output_path(model_name, metrics_dir)
        skip = done(path)
        for project in projects:
            for setting in settings:
                for seed in seeds:
                    for option in options:
                        if (model_name, project, setting, seed, option) in skip:
                            continue
                        row = run_one(model_name, project, setting, seed, n_iter,
                                      encoder=None if option == "kamei" else option)
                        save({**row, "encoder": option}, path, KEYS)
                        print(f"{model_name:8} {project:9} {setting} seed={seed} {option:8} "
                              f"AUC={row['auc']:.4f} F1={row['f1']:.4f} MCC={row['mcc']:.4f}",
                              flush=True)


def load(models, metrics_dir=METRICS_DIR):
    files = [output_path(m, metrics_dir) for m in models]
    files = [f for f in files if f.exists()]
    if not files:
        raise FileNotFoundError(f"nenhum encoders_*.csv em {metrics_dir}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def pair_means(res):
    # media das seeds em cada par projeto x cenario
    return (res.groupby(["model", "encoder", "project", "setting"], sort=False)[METRICS]
            .mean().reset_index())


def summarize(res):
    """Media de cada metrica por modelo e opcao, e a diferenca para o so Kamei."""
    out = pair_means(res).groupby(["model", "encoder"], sort=False)[METRICS].mean()
    out = out.reset_index()
    kamei = out[out["encoder"] == "kamei"].set_index("model")["auc"]
    out["auc_vs_kamei"] = out["auc"] - out["model"].map(kamei)
    order = {"model": MODELS, "encoder": OPTIONS}
    for col, values in order.items():
        out[col] = pd.Categorical(out[col], [v for v in values if v in set(out[col])])
    return out.sort_values(["model", "encoder"]).reset_index(drop=True)


def compare_to_kamei(res, metric):
    """Wilcoxon + Cliff de cada encoder contra o modelo so com Kamei. Par = projeto x cenario."""
    wide = pair_means(res).pivot_table(index=["model", "project", "setting"],
                                       columns="encoder", values=metric)
    rows = []
    for model_name, g in wide.groupby(level="model", sort=False):
        for option in [o for o in ENCODERS if o in g]:
            r = paired_test(g[option].to_numpy(), g["kamei"].to_numpy())
            rows.append({"metric": metric, "model": model_name, "encoder": option, **r})
    out = pd.DataFrame(rows)
    out["p_holm"] = out.groupby("model")["p_value"].transform(holm)
    out["verdict"] = out.apply(verdict, axis=1)
    return out


def defects_by_day(projects=PROJECTS):
    """Taxa de commits com defeito em cada dia da semana, no CSV do WP de cada projeto."""
    rows = []
    for project in projects:
        df = with_time(pd.read_csv(RAW / project / f"{project}_k_feature.csv"))
        bug = df["bug"] > 0
        rate = bug.groupby(df["weekday"]).mean()
        rows.append({"project": project, **{d: rate.get(i) for i, d in enumerate(DAYS)},
                     "todos": bug.mean()})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--projects", nargs="+", default=PROJECTS, choices=PROJECTS)
    parser.add_argument("--settings", nargs="+", default=SETTINGS, choices=SETTINGS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--encoders", nargs="+", default=OPTIONS, choices=OPTIONS)
    parser.add_argument("--n-iter", type=int, default=20,
                        help="combinações testadas na busca de hiperparâmetros")
    args = parser.parse_args()

    run(args.models, args.projects, args.settings, args.seeds, args.encoders, args.n_iter,
        METRICS_DIR)
    res = load(args.models, METRICS_DIR)
    summ = summarize(res)
    tests = pd.concat([compare_to_kamei(res, m) for m in METRICS], ignore_index=True)
    summ.to_csv(SUMMARY, index=False)
    tests.to_csv(TESTS, index=False)
    days = defects_by_day(args.projects)
    days.to_csv(DAYS_FILE, index=False)
    fig = plots.plot_encoder_comparison(res, NAMES)
    print("\n" + summ.to_string(index=False, float_format="%.4f"))
    print("\n" + tests[["metric", "model", "encoder", "median_diff", "wins", "losses", "p_holm",
                        "delta", "verdict"]].to_string(index=False, float_format="%.4f"))
    print("\n" + days.to_string(index=False, float_format="%.3f"))
    print("Salvo em " + ", ".join(str(p) for p in (SUMMARY, TESTS, DAYS_FILE, fig)))


if __name__ == "__main__":
    main()
