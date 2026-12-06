# graficos da comparacao final (#7), salvos em results/figures/
import matplotlib
import matplotlib.dates  # noqa: F401
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import MaxNLocator, MultipleLocator  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402

from src.data.loader import FEATURES, PROJECTS, ROOT, SETTINGS  # noqa: E402
from src.evaluation.metrics import METRIC_NAMES  # noqa: E402

FIGURES_DIR = ROOT / "results" / "figures"

# paleta categorica validada (8 cores, checada para daltonismo). Nao da pra gerar uma 9a cor
# que continue distinguivel, entao modelo novo precisa de cor em MODEL_COLORS
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# cor fixa por modelo (#26): a cor segue o modelo, e nao a posicao no ranking, entao um modelo
# que sobe de posicao nao repinta os outros. Os 8 modelos do grupo usam as 8 cores da paleta
MODEL_COLORS = {"lapredict": PALETTE[0], "random_forest": PALETTE[1],
                "hist_gradient_boosting": PALETTE[2], "mlp": PALETTE[3], "lightgbm": PALETTE[4],
                "xgboost": PALETTE[5], "svm": PALETTE[6], "lr_jit": PALETTE[7],
                # o ensemble (#47) e o 9o modelo e nao cabe na paleta. Fica em preto, que e a cor
                # mais escura e por isso se separa de todas (DeltaE OKLab >= 28 com as 8 cores e os
                # cinzas, tambem simulando daltonismo). Faz sentido: e a combinacao das arvores
                "ensemble": INK}
# os modelos de deep learning do artigo sao referencia: ficam em cinza, e como cinza nao
# separa bem tres series, cada um tem tambem uma forma (painel) ou hachura (barras)
REFERENCE_COLORS = {"deepjit": "#52514e", "cc2vec": "#807f78", "dbn_jit": "#aeada4"}
REFERENCE_MARKERS = {"deepjit": "triangle-up", "cc2vec": "square", "dbn_jit": "diamond"}
REFERENCE_HATCH = "///"


def model_colors(models):
    """Cor de cada modelo. Modelo desconhecido (ex.: nos testes) pega uma cor livre da paleta."""
    fixed = {**MODEL_COLORS, **REFERENCE_COLORS}
    colors = {m: fixed[m] for m in models if m in fixed}
    free = [c for c in PALETTE if c not in colors.values()]
    unknown = [m for m in models if m not in fixed]
    if len(unknown) > len(free):
        raise ValueError(f"sem cor livre para {unknown}: adicione o modelo em MODEL_COLORS")
    colors.update(zip(unknown, free))
    return {m: colors[m] for m in models}


def _style(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


# as 3 primeiras cores da paleta sao as que se distinguem entre si em qualquer combinacao
SETTING_COLORS = {"WP": PALETTE[0], "CP": PALETTE[1], "CP_crono": PALETTE[2]}


def _settings(comp):
    return [s for s in SETTINGS if s in set(comp["setting"])]


def metric_grid(n):
    """Linhas e colunas pra ter um painel por metrica (2 linhas)."""
    return 2, -(-n // 2)


def plot_metrics(comp, order, baseline="lapredict", path=None):
    """Um painel por metrica: cada ponto e um projeto x cenario, o traco preto e a media."""
    path = path or FIGURES_DIR / "comparacao_metricas.png"
    rows, cols = metric_grid(len(METRIC_NAMES))
    fig, axes = plt.subplots(rows, cols, figsize=(5.5 * cols, 7.5), facecolor=SURFACE)
    for ax in axes.flat[len(METRIC_NAMES):]:
        ax.set_visible(False)
    settings = _settings(comp)
    # um ponto por cenario em cada linha, lado a lado (+-0,12 com 2 cenarios, como antes)
    step = 0.24 if len(settings) == 2 else 0.2
    offsets = {s: step * (i - (len(settings) - 1) / 2) for i, s in enumerate(settings)}
    for ax, metric in zip(axes.flat, METRIC_NAMES):
        _style(ax)
        ax.set_title(METRIC_NAMES[metric], loc="left", color=INK, fontsize=11, fontweight="bold")
        models = [m for m in order if comp.loc[comp["model"] == m, metric].notna().any()]
        if not models:
            # ex.: resultados rodados antes da metrica existir
            ax.set_xticks([])
            ax.set_yticks([])
            ax.text(0.5, 0.5, "sem resultados", transform=ax.transAxes, ha="center",
                    color=MUTED, fontsize=10)
            continue
        for y, model in enumerate(models):
            sub = comp[comp["model"] == model]
            for setting, offset in offsets.items():
                vals = sub.loc[sub["setting"] == setting, metric].dropna()
                ax.scatter(vals, [y + offset] * len(vals), s=36, color=SETTING_COLORS[setting],
                           edgecolors=SURFACE, linewidths=1.5, zorder=3,
                           label=setting if y == 0 else None)
            ax.plot([sub[metric].mean()] * 2, [y - 0.3, y + 0.3], color=INK, linewidth=2, zorder=4)
        base = comp.loc[comp["model"] == baseline, metric].mean()
        ax.axvline(base, color=MUTED, linewidth=1, linestyle="--", zorder=2)
        ax.set_yticks(range(len(models)), models)
        ax.set_ylim(len(models) - 0.5, -0.5)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=len(settings), fontsize=9,
               labelcolor=INK_2)
    fig.suptitle(f"Modelos por métrica (6 projetos × {'/'.join(settings)}; traço = média; "
                 f"tracejado = média do {baseline})", x=0.01, ha="left", color=INK, fontsize=12)
    notes = []
    deep = sorted(set(comp.loc[comp["source"] == "autores", "model"]))
    if deep:
        notes.append(f"{', '.join(deep)}: só AUC e PR-AUC, das predições dos autores")
    paper = sorted(set(comp.loc[comp["source"] == "artigo", "model"]))
    if paper:
        notes.append(f"{', '.join(paper)}: só a AUC publicada no artigo")
    if notes:
        fig.text(0.01, 0.01, "; ".join(notes), color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_auc_by_project(comp, order, path=None):
    """Barras agrupadas de AUC: um grupo por projeto, um painel por cenario."""
    path = path or FIGURES_DIR / "auc_por_projeto.png"
    colors = model_colors(order)
    n = len(order)
    width = 0.8 / n
    settings = _settings(comp)
    fig, axes = plt.subplots(len(settings), 1, figsize=(11, 3.5 * len(settings)),
                             facecolor=SURFACE, sharey=True, squeeze=False)
    for ax, setting in zip(axes[:, 0], settings):
        _style(ax)
        ax.grid(axis="x", visible=False)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        sub = comp[comp["setting"] == setting].set_index(["model", "project"])["auc"]
        for i, model in enumerate(order):
            vals = [sub.get((model, p), float("nan")) for p in PROJECTS]
            xs = [x - 0.4 + width * (i + 0.5) for x in range(len(PROJECTS))]
            # gap de superficie entre barras vizinhas
            ax.bar(xs, vals, width=width, color=colors[model], edgecolor=SURFACE, linewidth=1,
                   hatch=REFERENCE_HATCH if model in REFERENCE_COLORS else None,
                   label=model if setting == settings[0] else None)
        ax.set_xticks(range(len(PROJECTS)), PROJECTS)
        ax.set_ylim(0.5, None)
        ax.set_title(setting, loc="left", color=INK, fontsize=11, fontweight="bold")
        ax.set_ylabel("AUC", color=INK_2, fontsize=9)
    # duas linhas pra nao cobrir o titulo
    fig.legend(loc="upper left", bbox_to_anchor=(0.01, 0.955), frameon=False, ncol=min(n, 5),
               fontsize=9, labelcolor=INK_2)
    fig.suptitle("AUC por projeto (eixo começa em 0,5, o acaso)", x=0.01, ha="left", color=INK,
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_effect_sizes(tests, baseline="lapredict", path=None, scenario=None):
    """Cliff's delta contra o baseline, um painel por metrica. Faixa cinza = efeito negligivel.

    `scenario` entra no titulo (ex.: "WP + CP cronológico" na comparacao realista da #24).
    """
    path = path or FIGURES_DIR / "cliffs_delta_lapredict.png"
    metrics = [m for m in METRIC_NAMES if m in set(tests["metric"])]
    rows = int(tests["metric"].value_counts().max())
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.2 * len(metrics) + 1, 3.8),
                             facecolor=SURFACE, squeeze=False)
    for ax, metric in zip(axes[0], metrics):
        _style(ax)
        sub = tests[tests["metric"] == metric].reset_index(drop=True)
        ax.axvspan(-0.147, 0.147, color=GRID, alpha=0.6, zorder=0)
        ax.axvline(0, color=AXIS, linewidth=1, zorder=1)
        colors = [PALETTE[0] if d > 0 else PALETTE[1] for d in sub["delta"]]
        ax.barh(range(len(sub)), sub["delta"], height=0.55, color=colors, zorder=2)
        for y, r in sub.iterrows():
            mark = "*" if r["p_holm"] < 0.05 else ""
            ha, x = ("left", r["delta"] + 0.04) if r["delta"] >= 0 else ("right", r["delta"] - 0.04)
            ax.text(x, y, f"{r['delta']:+.2f}{mark}", va="center", ha=ha, fontsize=8, color=INK_2)
        ax.set_yticks(range(len(sub)), sub["model"])
        # mesma altura de linha em todos os paineis, mesmo com um modelo so
        ax.set_ylim(rows - 0.5, -0.5)
        # folga pro rotulo nao encostar no nome
        ax.set_xlim(-1.4, 1.4)
        ax.set_title(METRIC_NAMES[metric], loc="left", color=INK, fontsize=11, fontweight="bold")
    where = f", {scenario}" if scenario else ""
    fig.suptitle(f"Cliff's delta contra o {baseline}{where} (positivo = melhor que o {baseline}; "
                 "* = p < 0,05 no Wilcoxon com Holm)", x=0.01, ha="left", color=INK, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


MODEL_NAMES = {"random_forest": "Random Forest", "hist_gradient_boosting": "HistGradientBoosting",
               "lapredict": "LApredict", "lightgbm": "LightGBM", "xgboost": "XGBoost",
               "lr_jit": "LR-JIT", "ensemble": "Ensemble"}


def plot_feature_importance(imp, path=None):
    path = path or FIGURES_DIR / "importancia_features.png"
    models = list(dict.fromkeys(imp["model"]))
    fig, axes = plt.subplots(1, len(models), figsize=(5.5 * len(models), 6), facecolor=SURFACE,
                             squeeze=False)
    for ax, model in zip(axes[0], models):
        _style(ax)
        sub = imp[imp["model"] == model]
        order = sub.groupby("feature")["importance_mean"].mean().sort_values(ascending=False)
        for y, feature in enumerate(order.index):
            for setting, offset in (("WP", -0.12), ("CP", 0.12)):
                vals = sub.loc[(sub["feature"] == feature) & (sub["setting"] == setting),
                               "importance_mean"]
                ax.scatter(vals, [y + offset] * len(vals), s=30, color=SETTING_COLORS[setting],
                           edgecolors=SURFACE, linewidths=1.2, zorder=3,
                           label=setting if y == 0 else None)
            ax.plot([order[feature]] * 2, [y - 0.3, y + 0.3], color=INK, linewidth=2, zorder=4)
        ax.axvline(0, color=AXIS, linewidth=1, zorder=1)
        ax.set_yticks(range(len(order)), order.index)
        ax.set_ylim(len(order) - 0.5, -0.5)
        ax.set_xlabel("queda da AUC ao embaralhar a feature", color=INK_2, fontsize=9)
        ax.set_title(MODEL_NAMES.get(model, model), loc="left", color=INK, fontsize=11,
                     fontweight="bold")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=2, fontsize=9,
               labelcolor=INK_2)
    fig.suptitle("Importância por permutação no teste (traço = média dos 6 projetos × WP/CP)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


SHAP_UNITS = {"random_forest": "pontos de probabilidade"}
SHAP_CMAP = matplotlib.colors.LinearSegmentedColormap.from_list(
    "shap", [PALETTE[0], "#cfcec6", PALETTE[1]])


def _swarm(x, rng, width=0.38, bins=60):
    # espalha os pontos na vertical conforme a densidade
    counts, edges = np.histogram(x, bins=bins)
    dens = counts[np.clip(np.digitize(x, edges[1:-1]), 0, bins - 1)] / counts.max()
    return rng.uniform(-1, 1, len(x)) * width * np.sqrt(dens)


def plot_shap_beeswarm(data, order, path=None, seed=0):
    """Um painel por modelo: cada ponto e um commit, colorido pelo valor da feature no projeto."""
    path = path or FIGURES_DIR / "shap_beeswarm.png"
    models = list(data)
    rng = np.random.default_rng(seed)
    n_rows = max(len(order[m]) for m in models)
    fig, axes = plt.subplots(1, len(models), figsize=(4.4 * len(models) + 1, 0.4 * n_rows + 2),
                             facecolor=SURFACE, squeeze=False, layout="constrained")
    for ax, model in zip(axes[0], models):
        _style(ax)
        sv, pct = data[model]
        for y, feature in enumerate(order[model]):
            j = FEATURES.index(feature)
            ax.scatter(sv[:, j], y + _swarm(sv[:, j], rng), c=pct[:, j], cmap=SHAP_CMAP,
                       vmin=0, vmax=1, s=5, linewidths=0, alpha=0.8, zorder=3)
        ax.axvline(0, color=AXIS, linewidth=1, zorder=1)
        ax.xaxis.set_major_formatter(lambda v, _: _br(v, "g"))
        ax.set_yticks(range(len(order[model])), order[model])
        ax.set_ylim(len(order[model]) - 0.5, -0.5)
        ax.set_xlabel(f"SHAP ({SHAP_UNITS.get(model, 'log-odds')})", color=INK_2, fontsize=9)
        ax.set_title(MODEL_NAMES.get(model, model), loc="left", color=INK, fontsize=11,
                     fontweight="bold")
    scale = plt.cm.ScalarMappable(cmap=SHAP_CMAP, norm=plt.Normalize(0, 1))
    cbar = fig.colorbar(scale, ax=axes[0].tolist(), fraction=0.015, pad=0.01, ticks=[0, 1])
    cbar.ax.set_yticklabels(["baixo", "alto"])
    cbar.set_label("valor da feature no projeto", color=INK_2, fontsize=9)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=INK_2, labelsize=8, length=0)
    fig.suptitle("SHAP no teste do WP: cada ponto é um commit, à direita do zero o risco sobe "
                 "(features em ordem de importância)", x=0.01, ha="left", color=INK,
                 fontsize=12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_calibration(y_true, probs, path=None):
    # curva de confiabilidade do simulador (#29), um traco por metodo
    path =path or FIGURES_DIR / "calibracao_simulador.png"
    fig, ax = plt.subplots(figsize=(6.5, 6), facecolor=SURFACE)
    _style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--", label="perfeita")
    for color, (name, prob) in zip(PALETTE, probs.items()):
        frac, mean = calibration_curve(y_true, prob, n_bins=10, strategy="quantile")
        ax.plot(mean, frac, marker="o", markersize=5, color=color, linewidth=2, label=name)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("probabilidade prevista", color=INK_2, fontsize=9)
    ax.set_ylabel("fração real de commits com defeito", color=INK_2, fontsize=9)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK_2, loc="upper left")
    ax.set_title("Calibração do simulador nos 10% finais de cada projeto", loc="left",
                 color=INK, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


SPLIT_COLORS = {"cronologica": PALETTE[0], "aleatoria": PALETTE[1]}
SPLIT_NAMES = {"cronologica": "cronológica (como no artigo)", "aleatoria": "aleatória"}


def _br(v, fmt=".3f"):
    return format(v, fmt).replace(".", ",").replace("-", "−")


def plot_random_split(res, path=None):
    # um dumbbell por projeto, da divisao cronologica pra aleatoria, um painel por modelo
    path = path or FIGURES_DIR / "divisao_aleatoria.png"
    models = list(dict.fromkeys(res["model"]))
    projects = [p for p in PROJECTS if p in set(res["project"])]
    by_project = res.groupby(["model", "divisao", "project"])["auc"].mean()
    rows = projects + ["média"]
    fig, axes = plt.subplots(1, len(models), figsize=(5.6 * len(models), 4.8), sharex=True,
                             facecolor=SURFACE, squeeze=False)
    for ax, model in zip(axes[0], models):
        _style(ax)
        vals = {s: [by_project[(model, s, p)] for p in projects] for s in SPLIT_COLORS}
        for s in vals:
            vals[s].append(sum(vals[s]) / len(projects))
        for y in range(len(rows)):
            a, b = vals["cronologica"][y], vals["aleatoria"][y]
            ax.plot([a, b], [y, y], color=AXIS, linewidth=2, solid_capstyle="round", zorder=2)
            for s in SPLIT_COLORS:
                ax.scatter(vals[s][y], y, s=70, color=SPLIT_COLORS[s], edgecolors=SURFACE,
                           linewidths=2, zorder=3, label=SPLIT_NAMES[s] if y == 0 else None)
        # so a linha da media ganha numero
        y = len(rows) - 1
        a, b = vals["cronologica"][y], vals["aleatoria"][y]
        ax.text(max(a, b) + 0.006, y, f"{_br(a)} → {_br(b)}", ha="left", va="center",
                fontsize=9, color=INK_2)
        ax.axhline(y - 0.5, color=GRID, linewidth=1, zorder=1)
        ax.set_yticks(range(len(rows)), rows)
        ax.get_yticklabels()[-1].set_fontweight("bold")
        ax.set_ylim(len(rows) - 0.5, -0.6)
        ax.set_xlabel("AUC no teste", color=INK_2, fontsize=9)
        ax.set_title(MODEL_NAMES.get(model, model), loc="left", color=INK, fontsize=11,
                     fontweight="bold", pad=20)
        ax.text(0, 1.02, f"aleatória − cronológica: {_br(b - a, '+.3f')} de AUC na média",
                transform=ax.transAxes, color=INK_2, fontsize=9)
    lo, hi = res.groupby(["model", "divisao", "project"])["auc"].mean().agg(["min", "max"])
    axes[0][0].set_xlim(lo - 0.02, hi + 0.04)
    axes[0][0].xaxis.set_major_formatter(lambda v, _: _br(v, ".2f"))
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=2, fontsize=9,
               labelcolor=INK_2)
    n_seeds = res["seed"].nunique()
    fig.suptitle(f"Divisão cronológica × aleatória no WP (média de {n_seeds} seeds)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.text(0.01, 0.01, "Cronológica: treina nos 80% mais antigos e testa nos 20% mais recentes. "
             "Aleatória: sorteia os 20% de teste. Mesmos hiperparâmetros nas duas.",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.93))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def _mil(v, _=None):
    return _br(v / 1000, "g") + " mil" if v >= 1000 else f"{v:g}"


def plot_learning_curve(res, path=None, highlight=("lapredict", "lightgbm")):
    # com 5 cores as linhas se confundem
    path = path or FIGURES_DIR / "curva_aprendizado.png"
    mean = (res.groupby(["project", "model", "treino"])
            .agg(n=("n_treino", "first"), auc=("auc", "mean")).reset_index())
    projects = [p for p in PROJECTS if p in set(res["project"])]
    models = list(dict.fromkeys(res["model"]))
    colors = model_colors([m for m in highlight if m in models])
    others = [m for m in models if m not in colors]
    rows, cols = metric_grid(len(projects))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3.4 * rows), sharex=True,
                             sharey=True, facecolor=SURFACE, squeeze=False)
    for ax in axes.flat[len(projects):]:
        ax.set_visible(False)
    for i, (ax, project) in enumerate(zip(axes.flat, projects)):
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        sub = mean[mean["project"] == project]
        current = sub.loc[sub["treino"] == "1x", "n"].iloc[0]
        ax.axvline(current, color=AXIS, linewidth=1, zorder=1)
        for model in others + list(colors):
            line = sub[sub["model"] == model].sort_values("n")
            if model in colors:
                ax.plot(line["n"], line["auc"], color=colors[model], linewidth=2, marker="o",
                        markersize=7, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3,
                        label=MODEL_NAMES.get(model, model) if i == 0 else None)
            else:
                first = i == 0 and model == others[0]
                names = ", ".join(MODEL_NAMES.get(m, m) for m in others)
                ax.plot(line["n"], line["auc"], color=MUTED, linewidth=1.2, alpha=0.6, zorder=2,
                        label=f"outras árvores ({names})" if first else None)
        if i == 0:
            ax.text(current, 1, " treino atual", transform=ax.get_xaxis_transform(), va="top",
                    fontsize=8, color=INK_2)
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks([1000, 3000, 10000, 30000])
        ax.xaxis.set_major_formatter(_mil)
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        ax.yaxis.set_major_formatter(lambda v, _: _br(v, ".2f"))
        ax.set_title(project, loc="left", color=INK, fontsize=11, fontweight="bold")
    for ax in axes[-1]:
        ax.set_xlabel("commits no treino", color=INK_2, fontsize=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("AUC no teste", color=INK_2, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    # cinza por ultimo na legenda
    order = sorted(range(len(labels)), key=lambda i: labels[i].startswith("outras"))
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left",
               bbox_to_anchor=(0.01, 0.94), frameon=False, ncol=len(labels), fontsize=9,
               labelcolor=INK_2)
    n_seeds = res["seed"].nunique()
    fig.suptitle(f"AUC no teste do WP com mais ou menos histórico no treino (média de {n_seeds} "
                 "seeds)", x=0.01, ha="left", color=INK, fontsize=12)
    fig.text(0.01, 0.01, "O treino são sempre os commits mais recentes antes do teste. O último "
             "ponto de cada linha é todo o histórico desde 2011.", color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_time_windows(res, wp_starts=None, path=None, highlight=("lapredict", "lightgbm"),
                      metric="auc"):
    """AUC de cada modelo em cada semestre de teste (#54), um painel por projeto.

    wp_starts: data do primeiro commit de teste do WP de cada projeto, marcada com uma linha.
    """
    import pandas as pd

    path = path or FIGURES_DIR / "janelas_auc.png"
    res = res.assign(meio=pd.to_datetime(res["inicio"]) + pd.DateOffset(months=3))
    projects = [p for p in PROJECTS if p in set(res["project"])]
    models = list(dict.fromkeys(res["model"]))
    colors = model_colors([m for m in highlight if m in models])
    others = [m for m in models if m not in colors]
    rows, cols = metric_grid(len(projects))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.4 * rows), sharex=True,
                             sharey=True, facecolor=SURFACE, squeeze=False)
    for ax in axes.flat[len(projects):]:
        ax.set_visible(False)
    for i, (ax, project) in enumerate(zip(axes.flat, projects)):
        _style(ax)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        sub = res[res["project"] == project]
        if wp_starts and project in wp_starts:
            ax.axvspan(wp_starts[project], sub["meio"].max() + pd.DateOffset(months=3),
                       color=GRID, alpha=0.45, zorder=0, linewidth=0)
            if i == 0:
                ax.text(wp_starts[project], 1, " teste do WP", transform=ax.get_xaxis_transform(),
                        va="top", fontsize=8, color=INK_2)
        for model in others + list(colors):
            line = sub[sub["model"] == model].sort_values("meio")
            if model in colors:
                ax.plot(line["meio"], line[metric], color=colors[model], linewidth=2, marker="o",
                        markersize=5, markeredgecolor=SURFACE, markeredgewidth=1, zorder=3,
                        label=MODEL_NAMES.get(model, model) if i == 0 else None)
            else:
                first = i == 0 and model == others[0]
                names = ", ".join(MODEL_NAMES.get(m, m) for m in others)
                ax.plot(line["meio"], line[metric], color=MUTED, linewidth=1.2, alpha=0.6,
                        zorder=2, label=f"outras árvores ({names})" if first else None)
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        ax.yaxis.set_major_formatter(lambda v, _: _br(v, ".2f"))
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
        ax.set_title(project, loc="left", color=INK, fontsize=11, fontweight="bold")
    for ax in axes[:, 0]:
        ax.set_ylabel(f"{METRIC_NAMES[metric]} no semestre", color=INK_2, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    order = sorted(range(len(labels)), key=lambda i: labels[i].startswith("outras"))
    fig.legend([handles[i] for i in order], [labels[i] for i in order], loc="upper left",
               bbox_to_anchor=(0.01, 0.94), frameon=False, ncol=len(labels), fontsize=9,
               labelcolor=INK_2)
    fig.suptitle(f"{METRIC_NAMES[metric]} em cada semestre de teste, treinando com todo o "
                 "histórico anterior", x=0.01, ha="left", color=INK, fontsize=12)
    fig.text(0.01, 0.01, "Cada ponto é um semestre (jan–jun ou jul–dez). A faixa cinza é o "
             "período do teste do WP, o único avaliado nos resultados principais.",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.03, 1, 0.9))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


SEARCH_PANELS = {"cv_auc": "AUC na validação − aleatória", "auc": "AUC no teste − aleatória",
                 "tune_s": "tempo da busca ÷ aleatória"}


def _delta(v, _=None, digits=3):
    # sem "−0,000" quando a diferenca arredonda pra zero
    return "0" if round(v, digits) == 0 else _br(v, f"+.{digits}f")


def _plot_vs_reference(res, by, names, ref, panels, title, note, path, seed=0):
    # cada opcao contra a referencia: um ponto cinza por projeto x cenario e a media em azul.
    # tempo (tune_s) vira razao, o resto e diferenca
    pairs = res.groupby(["model", "project", "setting", by])[list(panels)].mean()
    models = list(dict.fromkeys(res["model"]))
    options = [o for o in names if o != ref and o in set(res[by])]
    rng = np.random.default_rng(seed)
    fig = plt.figure(figsize=(13, 0.8 + (0.75 + 0.55 * len(options)) * len(models)),
                     facecolor=SURFACE, layout="constrained")
    columns = {m: [] for m in panels}
    for sub, model in zip(np.atleast_1d(fig.subfigures(len(models), 1)), models):
        sub.set_facecolor(SURFACE)
        n_seeds = res.loc[res["model"] == model, "seed"].nunique()
        seeds = "seed 0" if n_seeds == 1 else f"média de {n_seeds} seeds"
        sub.suptitle(f"{MODEL_NAMES.get(model, model)} ({seeds})", x=0.01, ha="left", color=INK,
                     fontsize=11, fontweight="bold")
        for ax, (metric, label) in zip(sub.subplots(1, len(panels)), panels.items()):
            _style(ax)
            wide = pairs[metric].xs(model, level="model").unstack(by)
            ratio = metric == "tune_s"
            ax.axvline(1 if ratio else 0, color=AXIS, linewidth=1.2, zorder=1)
            for y, o in enumerate(options):
                d = wide[o] / wide[ref] if ratio else wide[o] - wide[ref]
                ax.scatter(d, y + rng.uniform(-0.15, 0.15, len(d)), s=18, color=MUTED,
                           alpha=0.6, linewidths=0, zorder=2)
                m = d.mean()
                ax.scatter(m, y, s=80, color=PALETTE[0], edgecolors=SURFACE, linewidths=2,
                           zorder=3)
                text = _br(m, ".1f") + "×" if ratio else _delta(m, digits=4)
                ax.text(m, y - 0.3, text, ha="center", va="bottom", fontsize=8.5, color=INK_2)
            ax.set_yticks(range(len(options)), [names[o] for o in options])
            ax.set_ylim(len(options) - 0.5, -0.7)
            ax.set_title(label, loc="left", color=INK_2, fontsize=9)
            ax.xaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 5, 10]))
            ax.xaxis.set_major_formatter((lambda v, _: _br(v, "g") + "×") if ratio else _delta)
            columns[metric].append(ax)
    # mesma escala nas linhas de cada coluna
    for axs in columns.values():
        lo = min(a.get_xlim()[0] for a in axs)
        hi = max(a.get_xlim()[1] for a in axs)
        for a in axs:
            a.set_xlim(lo, hi)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=12)
    fig.supxlabel(note, x=0.01, ha="left", color=MUTED, fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path


def plot_search_comparison(res, names, path=None, seed=0):
    return _plot_vs_reference(
        res, "search", names, "random", SEARCH_PANELS,
        "Grid, AG e PSO contra a busca aleatória, com o mesmo número de avaliações",
        "Cada ponto cinza é um projeto × cenário (WP e CP). O azul é a média. À direita da linha, "
        "a busca teve AUC maior ou demorou mais que a aleatória.",
        path or FIGURES_DIR / "buscas.png", seed)


ENCODER_PANELS = {"auc": "AUC − só Kamei", "f1": "F1 − só Kamei", "mcc": "MCC − só Kamei"}


def plot_encoder_comparison(res, names, path=None, seed=0):
    return _plot_vs_reference(
        res, "encoder", names, "kamei", ENCODER_PANELS,
        "Dia da semana e hora do commit, com quatro encoders, contra o modelo só com Kamei",
        "Cada ponto cinza é um projeto × cenário (WP e CP). O azul é a média. À direita da linha, "
        "o dia e a hora melhoraram a métrica.",
        path or FIGURES_DIR / "encoders.png", seed)


def plot_bootstrap(res, path=None, method="semanas"):
    """Intervalo de 95% da diferenca de AUC para o LApredict (#55), um painel por cenario.

    Cada linha e um projeto, com um segmento por modelo. A linha vertical e a diferenca zero.
    """
    path = path or FIGURES_DIR / "bootstrap_auc.png"
    sub = res[res["metodo"] == method]
    settings = [s for s in SETTINGS if s in set(sub["setting"])]
    projects = [p for p in PROJECTS if p in set(sub["project"])]
    models = list(dict.fromkeys(sub["model"]))
    colors = model_colors(models)
    step = 0.8 / max(len(models), 1)
    fig, axes = plt.subplots(1, len(settings), figsize=(4.4 * len(settings), 0.75 * len(projects)
                                                        + 1.8),
                             sharey=True, sharex=True, facecolor=SURFACE, squeeze=False)
    for ax, setting in zip(axes[0], settings):
        _style(ax)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.axvline(0, color=INK_2, linewidth=1, zorder=1)
        for k, model in enumerate(models):
            m = sub[(sub["setting"] == setting) & (sub["model"] == model)].set_index("project")
            for i, project in enumerate(projects):
                if project not in m.index:
                    continue
                r = m.loc[project]
                y = i - 0.4 + step * (k + 0.5)
                ax.plot([r["ic_inferior"], r["ic_superior"]], [y, y], color=colors[model],
                        linewidth=2, solid_capstyle="round", zorder=2)
                ax.plot(r["diferenca"], y, "o", color=colors[model], markersize=5,
                        markeredgecolor=SURFACE, markeredgewidth=1, zorder=3,
                        label=MODEL_NAMES.get(model, model) if i == 0 else None)
        ax.set_yticks(range(len(projects)), projects)
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0)
        ax.xaxis.set_major_formatter(lambda v, _: _br(v, "+.2f") if v else "0")
        ax.set_title(setting, loc="left", color=INK, fontsize=11, fontweight="bold")
        ax.set_xlabel("AUC do modelo − AUC do LApredict", color=INK_2, fontsize=9)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.9), frameon=False,
               ncol=len(labels), fontsize=9, labelcolor=INK_2)
    fig.suptitle("Intervalo de 95% da diferença de AUC para o LApredict (bootstrap por semanas)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.text(0.01, 0.01, "Ponto: diferença no teste. Segmento: percentis 2,5 e 97,5 de 1000 "
             "sorteios de semanas inteiras de commits, os mesmos para os dois modelos.",
             color=MUTED, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 0.84))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path
