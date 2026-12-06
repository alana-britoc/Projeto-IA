"""Roda modelo x projeto x cenario x seed e salva em results/metrics/experimentos_<modelo>.csv

ex: python -m src.evaluation.run_experiment --models lr_jit --projects qt --seeds 0 1 2
"""
import argparse
import json
import time

import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit

from src.data.loader import PROJECTS, ROOT, SETTINGS, load_split
from src.evaluation.metrics import best_threshold, compute_metrics
from src.models.balance import apply_balance
from src.models.encoders import apply_encoder
from src.models.ensemble import NAME as ENSEMBLE, build_ensemble
from src.models.registry import MODELS, get_model
from src.models.search import SEARCHES

OUTPUT_DIR = ROOT / "results" / "metrics"


def output_path(model_name):
    # um arquivo por modelo pra dois PRs nao mexerem no mesmo csv
    return OUTPUT_DIR / f"experimentos_{model_name}.csv"


def tune(model, params, X, y, seed, n_iter, search="random"):
    """Busca aleatoria, grid, AG (ga) ou PSO (pso). Na grid, params e a grade e n_iter nao conta."""
    cv = TimeSeriesSplit(n_splits=3)
    if search in SEARCHES:
        best_params, best_score = SEARCHES[search](model, params, X, y, cv, seed, n_iter)
    elif search in ("random", "grid"):
        # refit=False pq o run_one treina o modelo final depois
        if search == "grid":
            s = GridSearchCV(model, params, scoring="roc_auc", cv=cv, n_jobs=-1, refit=False)
        else:
            s = RandomizedSearchCV(model, params, n_iter=n_iter, scoring="roc_auc", cv=cv,
                                   random_state=seed, n_jobs=-1, refit=False)
        s.fit(X, y)
        best_params, best_score = s.best_params_, s.best_score_
    else:
        raise ValueError(f"busca desconhecida: {search}")
    return clone(model).set_params(**best_params), best_params, best_score


def run_one(model_name, project, setting, seed, n_iter=20, search="random", balance=None,
            encoder=None, split=None, available=None):
    """balance: None (class_weight na busca), nenhum, class_weight ou smote (#49)
    encoder: None (so Kamei) ou o encoder do dia e da hora do commit (#50)
    ensemble (#47): sem busca, usa os best_params dos experimentos_*.csv dos quatro modelos
    split e available (#56): loader de outro dataset (ex.: ApacheJIT) e as features que ele tem.
    Feature que o dataset nao tem sai do modelo (o lt no ApacheJIT)"""
    if model_name == ENSEMBLE:
        if balance is not None or encoder is not None:
            raise ValueError("o ensemble so roda com as opcoes de cada modelo na busca")
        features, model = build_ensemble(project, setting, seed, OUTPUT_DIR)
        params = None
    else:
        features, model, params = get_model(model_name, seed)
        if available is not None:
            features = [f for f in features if f in available]
        if search == "grid" and params:
            params = MODELS[model_name]["grid"]
        features, model, params = apply_encoder(model, params, features, encoder, seed)
        model, params = apply_balance(model, params, features, balance, seed)
    d = (split or load_split)(project, setting, features)
    X, y = d["X_train"], d["y_train"]
    # os 20% finais do treino ficam so pro limiar, a busca nao olha eles
    cut = int(len(y) * 0.8)

    best_params, cv_auc, tune_s = {}, None, 0.0
    if params and n_iter > 0:
        t0 = time.perf_counter()
        model, best_params, cv_auc = tune(model, params, X[:cut], y[:cut], seed, n_iter, search)
        tune_s = time.perf_counter() - t0

    val_model = clone(model).fit(X[:cut], y[:cut])
    threshold = best_threshold(y[cut:], val_model.predict_proba(X[cut:])[:, 1])

    t0 = time.perf_counter()
    model.fit(X, y)
    train_s = time.perf_counter() - t0

    t0 = time.perf_counter()
    y_prob = model.predict_proba(d["X_test"])[:, 1]
    test_s = time.perf_counter() - t0

    row = {"model": model_name, "project": project, "setting": setting, "seed": seed,
           "n_train": len(y), "n_test": len(d["y_test"])}
    row.update(compute_metrics(d["y_test"], y_prob, threshold, effort=d["effort_test"]))
    row.update({"n_iter": n_iter if params else 0, "cv_auc": cv_auc,
                "best_params": json.dumps(best_params, default=float),
                "tune_s": tune_s, "train_s": train_s, "test_s": test_s})
    return row


def save(row, path=None, keys=("model", "project", "setting", "seed")):
    # salva a cada execucao pra nao perder a grade se parar no meio
    path = path or output_path(row["model"])
    new = pd.DataFrame([row])
    # junta com o que ja tinha rodado antes
    if path.exists():
        old = pd.read_csv(path)
        keys = list(keys)
        old = old[~old.set_index(keys).index.isin(new.set_index(keys).index)]
        new = pd.concat([old, new], ignore_index=True)
    # escreve em outro arquivo antes pra nao corromper o csv se cair na escrita
    tmp = path.with_suffix(".tmp")
    new.to_csv(tmp, index=False)
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    # o ensemble fica fora do padrao pq depende dos best_params dos outros modelos
    parser.add_argument("--models", nargs="+", default=list(MODELS),
                        choices=list(MODELS) + [ENSEMBLE])
    parser.add_argument("--projects", nargs="+", default=PROJECTS, choices=PROJECTS)
    parser.add_argument("--settings", nargs="+", default=SETTINGS, choices=SETTINGS)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument("--n-iter", type=int, default=20,
                        help="combinações testadas na busca de hiperparâmetros (0 desliga)")
    args = parser.parse_args()

    for model_name in args.models:
        for project in args.projects:
            for setting in args.settings:
                for seed in args.seeds:
                    r = run_one(model_name, project, setting, seed, args.n_iter)
                    save(r)
                    print(f"{model_name:10} {project:9} {setting} seed={seed}  "
                          f"AUC={r['auc']:.4f}  PR-AUC={r['pr_auc']:.4f}  "
                          f"F1={r['f1']:.4f}  MCC={r['mcc']:.4f}", flush=True)

    print("\nSalvo em " + ", ".join(str(output_path(m)) for m in args.models))


if __name__ == "__main__":
    main()
