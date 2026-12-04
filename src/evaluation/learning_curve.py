"""Curva de aprendizado: o mesmo teste do WP, com mais ou menos historico no treino

Uso: python -m src.evaluation.learning_curve
"""
import argparse

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.data.loader import FEATURES, PROJECTS, load_history
from src.evaluation import plots
from src.evaluation.compare import METRICS_DIR
from src.evaluation.feature_importance import best_params, fit
from src.evaluation.run_experiment import tune
from src.models.registry import MODELS as REGISTRY
from src.models.registry import get_model

MODELS = ["lapredict", "random_forest", "hist_gradient_boosting", "lightgbm", "xgboost"]
SEEDS = [0, 1, 2, 3, 4]
# em relacao ao treino atual do WP
MULTIPLES = [0.25, 0.5, 1, 2]
ALL = "todo"
OUTPUT = METRICS_DIR / "curva_aprendizado.csv"
OUTPUT_TUNED = METRICS_DIR / "curva_aprendizado_busca.csv"


def train_sizes(n_wp_train, n_history):
    sizes = {f"{m:g}x": int(n_wp_train * m) for m in MULTIPLES if n_wp_train * m < n_history}
    sizes[ALL] = n_history
    return sizes


def run_one(model_name, project, seed, d, n_iter=0, metrics_dir=METRICS_DIR):
    cols = [FEATURES.index(f) for f in REGISTRY[model_name]["features"]]
    space = REGISTRY[model_name].get("params")
    rows = []
    for label, n in train_sizes(d["n_wp_train"], len(d["y_train"])).items():
        # sempre os commits mais recentes antes do teste
        X, y = d["X_train"][-n:, cols], d["y_train"][-n:]
        if n_iter > 0 and space:
            _, model, _ = get_model(model_name, seed)
            cut = int(n * 0.8)
            model, _, _ = tune(model, space, X[:cut], y[:cut], seed, n_iter)
            model.fit(X, y)
        else:
            model = fit(model_name, best_params(model_name, project, "WP", seed, metrics_dir),
                        X, y, seed)
        prob = model.predict_proba(d["X_test"][:, cols])[:, 1]
        rows.append({"model": model_name, "project": project, "seed": seed, "treino": label,
                     "n_treino": n, "auc": roc_auc_score(d["y_test"], prob),
                     "pr_auc": average_precision_score(d["y_test"], prob)})
    return rows


def _by_project(res, metric):
    return res.groupby(["model", "project", "treino"])[metric].mean().unstack("treino")


def summary(res, metric="auc"):
    # o gerrit nao chega a 2x
    out = _by_project(res, metric).dropna(axis=1).groupby("model").mean()
    order = [f"{m:g}x" for m in MULTIPLES] + [ALL]
    models = [m for m in MODELS if m in out.index] + [m for m in out.index if m not in MODELS]
    return out.loc[models, [c for c in order if c in out.columns]]


def history_gain(res, metric="auc"):
    t = _by_project(res, metric)
    return (t[ALL] - t["1x"]).unstack("project")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    parser.add_argument("--projects", nargs="+", default=PROJECTS, choices=PROJECTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--n-iter", type=int, default=0,
                        help="refaz a busca em cada tamanho (0 usa os hiperparâmetros da busca "
                             "com o treino atual)")
    args = parser.parse_args()

    rows = []
    for project in args.projects:
        d = load_history(project)
        for model_name in args.models:
            for seed in args.seeds:
                rows += run_one(model_name, project, seed, d, args.n_iter)
            print(f"{project:9} {model_name} ok", flush=True)

    res = pd.DataFrame(rows)
    out = OUTPUT if args.n_iter == 0 else OUTPUT_TUNED
    res.to_csv(out, index=False)
    print("\nAUC média dos projetos por tamanho do treino (1x = treino atual do WP):")
    print(summary(res).round(3).to_string())
    print("\nAUC com o histórico todo menos AUC com o treino atual:")
    print(history_gain(res).round(3).to_string())
    saved = [str(out)]
    if args.n_iter == 0:
        saved.append(str(plots.plot_learning_curve(res)))
    print("\nSalvo em " + " e ".join(saved))


if __name__ == "__main__":
    main()
