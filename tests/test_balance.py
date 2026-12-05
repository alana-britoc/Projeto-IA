import pytest

from src.data.loader import FEATURES
from src.models.balance import apply_balance
from src.models.registry import get_model


def test_sem_opcao_nao_muda_nada():
    _, model, params = get_model("lightgbm")
    m, p = apply_balance(model, params, FEATURES, None)
    assert m is model
    assert p is params


@pytest.mark.parametrize("model_name", ["lightgbm", "random_forest"])
def test_class_weight_sai_da_busca_e_fica_fixo(model_name):
    for balance, esperado in (("nenhum", None), ("class_weight", "balanced")):
        _, model, params = get_model(model_name)
        m, p = apply_balance(model, params, FEATURES, balance)
        assert m.get_params()["class_weight"] == esperado
        assert "class_weight" not in p
        assert set(p) == set(params) - {"class_weight"}