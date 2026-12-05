"""Tratamento do desbalanceamento das classes (#49): nenhum ou class_weight

Sem opcao (None), o modelo fica como no registry, com o class_weight como opcao da busca.
Com uma opcao, o class_weight sai da busca e fica fixo.
"""
import numpy as np

BALANCES = ["nenhum", "class_weight"]


def signed_log1p(X):
    # log1p que aceita negativo, caso algum csv tenha valor estranho
    return np.sign(X) * np.log1p(np.abs(X))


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
    return model, params
