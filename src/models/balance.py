"""Tratamento do desbalanceamento das classes (#49): nenhum, class_weight ou SMOTE

Sem opcao (None), o modelo fica como no registry, com o class_weight como opcao da busca.
Com uma opcao, o class_weight sai da busca e fica fixo.

No SMOTE o modelo vai pra um Pipeline do imblearn, que so reamostra no fit. O predict_proba
nao reamostra, entao a validacao do limiar, o teste e os folds de validacao da busca ficam
sem exemplos sinteticos.
"""
import numpy as np
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

BALANCES = ["nenhum", "class_weight", "smote"]
# o fix e 0/1. O SMOTE normal geraria valores tipo 0,37, o SMOTENC sorteia uma das categorias
CATEGORICAL = ["fix"]


def signed_log1p(X):
    # log1p que aceita negativo, caso algum csv tenha valor estranho
    return np.sign(X) * np.log1p(np.abs(X))


def smote_pipeline(model, features, seed):
    """log1p + padronizacao, SMOTENC e o modelo.

    O SMOTE usa distancia euclidiana, e sem isso o lt (milhares) dominaria o entrophy (0 a 1).
    As duas transformacoes sao monotonicas, entao pras arvores nao mudam nada.
    """
    cat = [i for i, f in enumerate(features) if f in CATEGORICAL]
    num = [i for i in range(len(features)) if i not in cat]
    prep = ColumnTransformer([
        ("num", make_pipeline(FunctionTransformer(signed_log1p), StandardScaler()), num),
        ("cat", "passthrough", cat),
    ])
    # o ColumnTransformer poe as categoricas no fim
    smote = SMOTENC(categorical_features=list(range(len(num), len(features))),
                    random_state=seed)
    return Pipeline([("prep", prep), ("smote", smote), ("clf", model)])


def apply_balance(model, params, features, balance, seed=0):
    """Devolve (modelo, espaco de busca) com o tratamento escolhido."""
    if balance is None:
        return model, params
    if balance not in BALANCES:
        raise ValueError(f"balanceamento desconhecido: {balance}. Opções: {', '.join(BALANCES)}")
    if "class_weight" not in model.get_params():
        raise ValueError(f"{type(model).__name__} não tem class_weight")

    params = {k: v for k, v in (params or {}).items() if k != "class_weight"}
    model = model.set_params(class_weight="balanced" if balance == "class_weight" else None)
    if balance == "smote":
        model = smote_pipeline(model, features, seed)
        params = {f"clf__{k}": v for k, v in params.items()}
    return model, params
