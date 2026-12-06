import json

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder

from src.data.loader import FEATURES, TIME_FEATURES
from src.evaluation import run_experiment
from src.models.encoders import ENCODERS, apply_encoder, cyclic, make_encoder
from src.models.registry import get_model


def _dados(n=700, seed=0, bug=None):
    # 14 features de Kamei aleatorias, dia da semana e hora
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.normal(size=(n, len(FEATURES))), rng.integers(0, 7, n),
                         rng.integers(0, 24, n)]).astype(float)
    y = bug(X) if bug else (X[:, 0] + rng.normal(size=n) > 0).astype(int)
    return X, y


@pytest.mark.parametrize("nome, colunas", [("ordinal", 2), ("onehot", 7 + 24), ("target", 2),
                                           ("ciclico", 4)])
def test_colunas_de_cada_encoder(nome, colunas):
    X, y = _dados()
    assert make_encoder(nome).fit_transform(X[:, -2:], y).shape == (len(y), colunas)


def test_ordinal_mantem_dia_e_hora():
    X, y = _dados()
    assert np.array_equal(make_encoder("ordinal").fit_transform(X[:, -2:], y), X[:, -2:])


def test_one_hot_tem_todas_as_horas_mesmo_sem_commit_nelas():
    X, y = _dados()
    treino = X[X[:, -1] < 12]
    enc = make_encoder("onehot").fit(treino[:, -2:])
    assert enc.transform(X[:, -2:]).shape[1] == 31


def test_ciclico_deixa_domingo_perto_de_segunda_e_23h_perto_de_0h():
    z = cyclic([[0, 0], [6, 23], [3, 12]])
    assert z[0].tolist() == pytest.approx([0, 0, 1, 1])
    perto = np.linalg.norm(z[0] - z[1])
    longe = np.linalg.norm(z[0] - z[2])
    assert perto < longe


def test_encoder_desconhecido_da_erro():
    with pytest.raises(ValueError):
        make_encoder("binario")


def test_sem_encoder_nao_muda_nada():
    features, model, params = get_model("lightgbm")
    assert apply_encoder(model, params, features, None) == (features, model, params)


@pytest.mark.parametrize("nome", ["lightgbm", "lr_jit"])
def test_encoder_acrescenta_dia_e_hora_e_prefixa_a_busca(nome):
    features, model, params = get_model(nome)
    f, m, p = apply_encoder(model, params, features, "onehot")
    assert f == FEATURES + TIME_FEATURES
    assert isinstance(m, Pipeline) and m.named_steps["clf"] is model
    assert list(p) == [f"clf__{k}" for k in params]
    m.set_params(**{k: v.rvs(random_state=0) if hasattr(v, "rvs") else v[0]
                    for k, v in p.items()})


def test_target_encoding_so_aprende_com_o_treino():
    X, y = _dados()
    features, model, params = get_model("lr_jit")
    _, m, _ = apply_encoder(model, params, features, "target", seed=0)
    m.fit(X[:500], y[:500])
    enc = m.named_steps["enc"].named_transformers_["tempo"]
    so_treino = TargetEncoder(target_type="binary").fit(X[:500, -2:], y[:500])
    for a, b in zip(enc.encodings_, so_treino.encodings_):
        assert np.allclose(a, b)


@pytest.mark.parametrize("nome", ENCODERS)
def test_modelo_linear_e_um_dia_isolado(nome):
    # so os commits de sexta tem defeito. One-hot, target e seno/cosseno acham, e o ordinal nao
    # consegue, porque no modelo linear a sexta fica no meio da escala
    X, y = _dados(bug=lambda X: (X[:, -2] == 4).astype(int))
    features, model, params = get_model("lr_jit")
    _, m, _ = apply_encoder(model, params, features, nome)
    auc = roc_auc_score(y[500:], m.fit(X[:500], y[:500]).predict_proba(X[500:])[:, 1])
    assert (auc < 0.75) if nome == "ordinal" else (auc > 0.95)


@pytest.fixture
def pedidas(monkeypatch):
    out = []

    def fake_split(project, setting, features):
        out.append(list(features))
        X, y = _dados(n=300)
        X = X if "weekday" in features else X[:, :len(FEATURES)]
        return {"X_train": X[:240], "y_train": y[:240], "X_test": X[240:], "y_test": y[240:],
                "ids_test": np.arange(60), "effort_test": np.full(60, 10.0)}

    monkeypatch.setattr(run_experiment, "load_split", fake_split)
    return out


@pytest.mark.parametrize("encoder", [None] + ENCODERS)
def test_run_one_com_cada_encoder(pedidas, encoder):
    row = run_experiment.run_one("lr_jit", "qt", "WP", 0, n_iter=2, encoder=encoder)
    assert pedidas == [FEATURES if encoder is None else FEATURES + TIME_FEATURES]
    best = json.loads(row["best_params"])
    assert all(k.startswith("clf__") for k in best) == (encoder is not None)
    assert 0 <= row["auc"] <= 1
