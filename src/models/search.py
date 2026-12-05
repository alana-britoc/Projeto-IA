"""Algoritmo genetico e PSO pra busca de hiperparametros (#48)

Cada candidato e um vetor em [0, 1], um numero por hiperparametro, que o decode transforma
nos parametros do modelo. Inteiros e categoricos caem na faixa que corresponde ao numero.
A validacao e a mesma do RandomizedSearchCV: AUC media nos folds do cv
"""
import numpy as np
from sklearn.base import clone
from sklearn.metrics import get_scorer
from sklearn.utils.parallel import Parallel, delayed

POP = 8


def decode(space, u):
    params = {}
    for (name, dist), x in zip(space.items(), u):
        if isinstance(dist, list):
            params[name] = dist[min(int(x * len(dist)), len(dist) - 1)]
            continue
        lo, hi = dist.support()
        if dist.dist.name == "randint":
            params[name] = int(lo + min(int(x * (hi - lo + 1)), hi - lo))
        elif dist.dist.name == "loguniform":
            params[name] = float(lo * (hi / lo) ** x)
        else:
            params[name] = float(lo + x * (hi - lo))
    return params


def _key(params):
    return tuple(sorted(params.items()))


def _score(model, X, y, train, test):
    model.fit(X[train], y[train])
    return get_scorer("roc_auc")(model, X[test], y[test])


def evaluate(model, candidates, X, y, cv, cache):
    # candidato repetido nao treina de novo
    folds = list(cv.split(X))
    new = list({_key(c): c for c in candidates if _key(c) not in cache}.values())
    scores = Parallel(n_jobs=-1)(delayed(_score)(clone(model).set_params(**c), X, y, tr, te)
                                 for c in new for tr, te in folds)
    for i, c in enumerate(new):
        cache[_key(c)] = float(np.mean(scores[i * len(folds):(i + 1) * len(folds)]))
    return np.array([cache[_key(c)] for c in candidates])


def _tournament(rng, fit, n):
    i, j = rng.integers(len(fit), size=(2, n))
    return np.where(fit[i] >= fit[j], i, j)


def genetic(model, space, X, y, cv, seed, budget, pop=POP, p_mut=0.2, sigma=0.15):
    """AG (mu + lambda): torneio, crossover uniforme e mutacao gaussiana."""
    rng = np.random.default_rng(seed)
    pop = min(pop, budget)
    cache = {}
    U = rng.random((pop, len(space)))
    fit = evaluate(model, [decode(space, u) for u in U], X, y, cv, cache)
    for _ in range(budget // pop - 1):
        a, b = _tournament(rng, fit, pop), _tournament(rng, fit, pop)
        kids = np.where(rng.random(U.shape) < 0.5, U[a], U[b])
        mutate = rng.random(U.shape) < p_mut
        kids = np.clip(kids + mutate * rng.normal(0, sigma, U.shape), 0, 1)
        kid_fit = evaluate(model, [decode(space, u) for u in kids], X, y, cv, cache)
        # pais e filhos disputam as vagas, entao o melhor nunca se perde
        U, fit = np.vstack([U, kids]), np.concatenate([fit, kid_fit])
        keep = np.argsort(-fit, kind="stable")[:pop]
        U, fit = U[keep], fit[keep]
    best = int(np.argmax(fit))
    return decode(space, U[best]), float(fit[best])


def pso(model, space, X, y, cv, seed, budget, swarm=POP, w=0.7, c1=1.5, c2=1.5, vmax=0.3):
    """PSO global: cada particula vai pro proprio melhor e pro melhor do enxame."""
    rng = np.random.default_rng(seed)
    swarm = min(swarm, budget)
    cache = {}
    pos = rng.random((swarm, len(space)))
    vel = rng.uniform(-vmax, vmax, pos.shape)
    fit = evaluate(model, [decode(space, u) for u in pos], X, y, cv, cache)
    best_pos, best_fit = pos.copy(), fit.copy()
    for _ in range(budget // swarm - 1):
        g = best_pos[np.argmax(best_fit)]
        r1, r2 = rng.random((2, *pos.shape))
        vel = np.clip(w * vel + c1 * r1 * (best_pos - pos) + c2 * r2 * (g - pos), -vmax, vmax)
        pos = np.clip(pos + vel, 0, 1)
        fit = evaluate(model, [decode(space, u) for u in pos], X, y, cv, cache)
        better = fit > best_fit
        best_pos[better], best_fit[better] = pos[better], fit[better]
    best = int(np.argmax(best_fit))
    return decode(space, best_pos[best]), float(best_fit[best])


SEARCHES = {"ga": genetic, "pso": pso}
