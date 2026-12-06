"""Encoders das features de tempo (#50): ordinal, one-hot, target encoding e seno/cosseno

O encoder fica num Pipeline antes do modelo, entao so aprende com o que o modelo esta treinando
(cada fold da busca, a validacao do limiar e o treino final). Isso importa no target encoding,
que usa o rotulo.
"""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder, OrdinalEncoder,
                                   TargetEncoder)

from src.data.loader import TIME_FEATURES

PERIODS = {"weekday": 7, "hour": 24}
ENCODERS = ["ordinal", "onehot", "target", "ciclico"]


def cyclic(X):
    # domingo fica perto de segunda, e 23h perto de 0h
    angle = 2 * np.pi * np.asarray(X, dtype=float) / [PERIODS[f] for f in TIME_FEATURES]
    return np.hstack([np.sin(angle), np.cos(angle)])


def make_encoder(name, seed=0):
    categories = [np.arange(PERIODS[f], dtype=float) for f in TIME_FEATURES]
    if name == "ordinal":
        # dia e hora ja chegam como inteiros em ordem, entao o ordinal mantem os valores
        return OrdinalEncoder(categories=categories)
    if name == "onehot":
        return OneHotEncoder(categories=categories, sparse_output=False)
    if name == "target":
        # o cross fitting so roda dentro do treino, e evita que o commit veja o proprio rotulo
        return TargetEncoder(target_type="binary",
                             cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    if name == "ciclico":
        return FunctionTransformer(cyclic)
    raise ValueError(f"encoder desconhecido: {name}. Opções: {', '.join(ENCODERS)}")


def apply_encoder(model, params, features, encoder, seed=0):
    """Devolve (features, modelo, espaco de busca) com dia e hora codificados pelo encoder."""
    if encoder is None:
        return features, model, params
    features = list(features) + TIME_FEATURES
    cols = list(range(len(features) - len(TIME_FEATURES), len(features)))
    prep = ColumnTransformer([("tempo", make_encoder(encoder, seed), cols)],
                             remainder="passthrough")
    params = {f"clf__{k}": v for k, v in (params or {}).items()}
    return features, Pipeline([("enc", prep), ("clf", model)]), params
