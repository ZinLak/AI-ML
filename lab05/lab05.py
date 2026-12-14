"""Лабораторная работа №5. Кластеризация.

Вариант 22: набор данных Folio (UCI, id 338) — 637 фотографий листьев 32 видов растений.
Задача: разбить выборку на классы, соответствующие видам растений.

Шаги работы:
1. Сегментация листа на каждом изображении и вычисление числовых признаков формы, цвета
   и текстуры (модуль leaf_features.py) -> features.csv.
2. Масштабирование признаков (StandardScaler).
3. Кластеризация шестью алгоритмами scikit-learn: KMeans, AgglomerativeClustering,
   GaussianMixture, DBSCAN, SpectralClustering, AffinityPropagation.
4. Эксперименты по подбору параметров каждого алгоритма; оценка по внешним метрикам
   (ARI, NMI, V-мера — по известным видам) и внутренним (силуэт, индекс Дэвиса–Болдина).
5. Сравнение алгоритмов, визуализация (t-SNE), матрица соответствия кластеров видам.

Запуск:  python lab05.py            (≈ 3-5 минут; рисунки и таблицы -> results/)
         python lab05.py --rebuild  (заново извлечь признаки из изображений, ≈ 1 минута)
"""
import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import (DBSCAN, AffinityPropagation, AgglomerativeClustering, KMeans,
                             SpectralClustering)
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import f_classif
from sklearn.manifold import TSNE
from sklearn.metrics import (adjusted_rand_score, completeness_score, davies_bouldin_score,
                             homogeneity_score, normalized_mutual_info_score, silhouette_score,
                             v_measure_score)
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

BASE = Path(__file__).resolve().parent
IMG_DIR = BASE / "data" / "images"
RES = BASE / "results"
SEED = 22
N_SEEDS = 10
K_TRUE = 32

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})

SHAPE = ["rel_area", "aspect_pca", "eccentricity", "solidity", "circularity", "perim_ratio",
         "rect_elong", "rect_fill", "n_defects", "defect_depth", "hu1", "hu2", "hu3", "hu4",
         "hu5", "hu6", "radial_std", "radial_minmax", "fd1", "fd2", "fd3", "fd4", "fd5", "fd_hf",
         "width1", "width2", "width3", "width4", "width5", "wmax_pos"]
COLOUR = ["mean_L", "std_L", "mean_a", "std_a", "mean_b", "std_b", "mean_S", "mean_V",
          "hue_cos", "hue_sin"]
TEXTURE = ["grad_mean", "lap_var"]


# ===================================================================== признаки
def load_features(rebuild=False):
    path = BASE / "features.csv"
    if path.exists() and not rebuild:
        return pd.read_csv(path)
    from leaf_features import extract_features
    rows = []
    for p in sorted(IMG_DIR.glob("*/*.jpg")):
        d = extract_features(p)
        d["species"], d["file"] = p.parent.name, p.name
        rows.append(d)
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    return df


def save_segmentation_figure():
    """Примеры исходных изображений и найденных контуров."""
    from PIL import Image
    from skimage import morphology
    from leaf_features import segment
    species = sorted(p.name for p in IMG_DIR.iterdir() if p.is_dir())
    pick = species[::4][:8]
    fig, axes = plt.subplots(2, 8, figsize=(16, 5.2))
    for j, sp in enumerate(pick):
        f = sorted((IMG_DIR / sp).glob("*.jpg"))[0]
        rgb = np.asarray(Image.open(f).convert("RGB"))
        m = segment(rgb)
        edge = m ^ morphology.erosion(m, morphology.disk(2))
        ov = rgb.copy()
        ov[edge] = [255, 0, 0]
        axes[0, j].imshow(rgb)
        axes[0, j].set_title(sp, fontsize=8)
        axes[1, j].imshow(ov)
        for a in axes[:, j]:
            a.axis("off")
    plt.tight_layout()
    plt.savefig(RES / "fig_segmentation.png")
    plt.close()


# ===================================================================== метрики
def purity(y, c):
    tab = pd.crosstab(c, y)
    return tab.max(axis=1).sum() / len(y)


def evaluate(X, c, y):
    """Внешние и внутренние метрики; метка -1 (шум DBSCAN) считается отдельным классом."""
    c = np.asarray(c)
    core = c != -1
    ncl = len(set(c[core]))
    r = {"n_clusters": ncl, "noise_frac": 1 - core.mean(),
         "ARI": adjusted_rand_score(y, c), "NMI": normalized_mutual_info_score(y, c),
         "homogeneity": homogeneity_score(y, c), "completeness": completeness_score(y, c),
         "V": v_measure_score(y, c), "purity": purity(y, c)}
    if 2 <= ncl <= core.sum() - 1:
        r["silhouette"] = silhouette_score(X[core], c[core])
        r["DBI"] = davies_bouldin_score(X[core], c[core])
    else:
        r["silhouette"] = r["DBI"] = np.nan
    return r


def line_plot(df, x, ys, title, fname, xlabel, hue=None, vline=None, figsize=(11, 4)):
    fig, axes = plt.subplots(1, len(ys), figsize=figsize)
    axes = np.atleast_1d(axes)
    for ax, (col, lab) in zip(axes, ys):
        if hue is None:
            ax.plot(df[x], df[col], "o-", ms=3)
        else:
            for h, g in df.groupby(hue):
                ax.plot(g[x], g[col], "o-", ms=3, label=str(h))
            ax.legend(fontsize=8, title=hue)
        if vline:
            ax.axvline(vline, color="gray", ls="--", lw=1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(lab)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(RES / fname)
    plt.close()


def heatmap(M, xt, yt, title, fname, xlabel, ylabel, fmt="{:.2f}", cmap="viridis", ax=None):
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(1.0 + 0.8 * len(xt), 1.0 + 0.55 * len(yt)))
    im = ax.imshow(M, cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(xt)), [str(v) for v in xt])
    ax.set_yticks(range(len(yt)), [str(v) for v in yt])
    ax.grid(False)
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isfinite(M[i, j]):
                ax.text(j, i, fmt.format(M[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if M[i, j] < np.nanmax(M) * 0.6 else "black")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    if own:
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        plt.savefig(RES / fname)
        plt.close()
    return im


# ===================================================================== эксперименты
def exp_scalers(df, feats, y):
    rows = []
    X0 = df[feats].to_numpy()
    for name, sc in [("без масштабирования", None), ("StandardScaler", StandardScaler()),
                     ("MinMaxScaler", MinMaxScaler()), ("RobustScaler", RobustScaler())]:
        X = X0 if sc is None else sc.fit_transform(X0)
        c = KMeans(K_TRUE, n_init=10, random_state=SEED).fit_predict(X)
        rows.append({"масштабирование": name, **evaluate(X, c, y)})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "scalers.csv", index=False)
    return out


def exp_feature_groups(df, y):
    rows = []
    groups = {"только форма": SHAPE, "только цвет": COLOUR, "форма + цвет": SHAPE + COLOUR,
              "форма + цвет + текстура": SHAPE + COLOUR + TEXTURE}
    for name, cols in groups.items():
        X = StandardScaler().fit_transform(df[cols])
        for alg, c in [("KMeans", KMeans(K_TRUE, n_init=10, random_state=SEED).fit_predict(X)),
                       ("Ward", AgglomerativeClustering(K_TRUE).fit_predict(X))]:
            rows.append({"набор признаков": name, "число признаков": len(cols), "алгоритм": alg,
                         **evaluate(X, c, y)})
    out = pd.DataFrame(rows)
    out.to_csv(RES / "feature_groups.csv", index=False)
    return out


def exp_kmeans(X, y):
    rows = []
    for k in range(2, 51):
        km = KMeans(k, n_init=10, random_state=SEED).fit(X)
        rows.append({"k": k, "inertia": km.inertia_, **evaluate(X, km.labels_, y)})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(RES / "kmeans_k.csv", index=False)
    line_plot(sweep, "k", [("inertia", "Инерция"), ("silhouette", "Силуэт"),
                           ("ARI", "ARI"), ("NMI", "NMI")], "KMeans: зависимость от числа кластеров",
              "fig_kmeans_k.png", "k", vline=K_TRUE, figsize=(15, 3.6))
    # инициализация и устойчивость при k = 32
    rows = []
    for init in ["k-means++", "random"]:
        for n_init in [1, 10]:
            for seed in range(N_SEEDS):
                km = KMeans(K_TRUE, init=init, n_init=n_init, random_state=seed).fit(X)
                rows.append({"init": init, "n_init": n_init, "seed": seed,
                             "inertia": km.inertia_, **evaluate(X, km.labels_, y)})
    init_df = pd.DataFrame(rows)
    init_df.to_csv(RES / "kmeans_init_runs.csv", index=False)
    summ = init_df.groupby(["init", "n_init"])[["inertia", "ARI", "NMI", "silhouette"]].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(RES / "kmeans_init.csv", index=False)
    return sweep, summ.reset_index()


def exp_agglomerative(X, y):
    rows = []
    for link in ["ward", "complete", "average", "single"]:
        for k in range(2, 51):
            c = AgglomerativeClustering(k, linkage=link).fit_predict(X)
            rows.append({"linkage": link, "k": k, **evaluate(X, c, y)})
    for metric in ["manhattan", "cosine"]:
        for link in ["complete", "average"]:
            for k in range(2, 51):
                c = AgglomerativeClustering(k, linkage=link, metric=metric).fit_predict(X)
                rows.append({"linkage": f"{link}/{metric}", "k": k, **evaluate(X, c, y)})
    sweep = pd.DataFrame(rows)
    sweep.to_csv(RES / "agglomerative.csv", index=False)
    main = sweep[sweep.linkage.isin(["ward", "complete", "average", "single"])]
    line_plot(main, "k", [("ARI", "ARI"), ("silhouette", "Силуэт")],
              "Иерархическая кластеризация: тип связи", "fig_agglomerative.png", "k",
              hue="linkage", vline=K_TRUE, figsize=(11, 3.8))
    Z = linkage(X, "ward")
    plt.figure(figsize=(12, 4.5))
    dendrogram(Z, truncate_mode="lastp", p=40, leaf_font_size=8, color_threshold=Z[-(K_TRUE - 1), 2])
    plt.axhline(Z[-(K_TRUE - 1), 2], color="r", ls="--", lw=1, label=f"отсечение на {K_TRUE} кластерах")
    plt.xlabel("Кластеры (в скобках — число объектов)")
    plt.ylabel("Расстояние Уорда")
    plt.legend()
    plt.title("Дендрограмма (метод Уорда, последние 40 объединений)")
    plt.tight_layout()
    plt.savefig(RES / "fig_dendrogram.png")
    plt.close()
    return sweep


def exp_gmm(X, y):
    rows = []
    for cov in ["spherical", "diag", "tied", "full"]:
        for k in list(range(2, 41, 2)) + [K_TRUE]:
            if (cov, k) in {(r["covariance"], r["k"]) for r in rows}:
                continue
            gm = GaussianMixture(k, covariance_type=cov, reg_covar=1e-2, n_init=3,
                                 random_state=SEED).fit(X)
            c = gm.predict(X)
            rows.append({"covariance": cov, "k": k, "BIC": gm.bic(X), "AIC": gm.aic(X),
                         **evaluate(X, c, y)})
    sweep = pd.DataFrame(rows).sort_values(["covariance", "k"])
    sweep.to_csv(RES / "gmm.csv", index=False)
    line_plot(sweep, "k", [("BIC", "BIC"), ("ARI", "ARI"), ("silhouette", "Силуэт")],
              "GaussianMixture: тип ковариационной матрицы", "fig_gmm.png", "k", hue="covariance",
              vline=K_TRUE, figsize=(15, 3.8))
    return sweep


def exp_dbscan(X, y):
    # eps ориентируем по расстояниям до k-го соседа
    d = np.sort(euclidean_distances(X), axis=1)
    plt.figure(figsize=(6, 4))
    for m in [3, 5, 10]:
        plt.plot(np.sort(d[:, m]), label=f"{m}-й сосед")
    plt.xlabel("Объекты, отсортированные по расстоянию")
    plt.ylabel("Расстояние до k-го соседа")
    plt.legend()
    plt.title("График k-расстояний для выбора eps")
    plt.tight_layout()
    plt.savefig(RES / "fig_kdist.png")
    plt.close()
    eps_grid = np.round(np.arange(1.5, 7.01, 0.25), 2)
    ms_grid = [2, 3, 4, 5, 8, 10, 15]
    rows = []
    for ms in ms_grid:
        for eps in eps_grid:
            c = DBSCAN(eps=eps, min_samples=ms).fit_predict(X)
            rows.append({"eps": eps, "min_samples": ms, **evaluate(X, c, y)})
    grid = pd.DataFrame(rows)
    grid.to_csv(RES / "dbscan_grid.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(17, 3.9))
    for ax, col, ttl in zip(axes, ["ARI", "n_clusters", "noise_frac"],
                            ["ARI", "Число кластеров", "Доля шума"]):
        M = grid.pivot(index="min_samples", columns="eps", values=col).to_numpy()
        im = heatmap(M, eps_grid[::2], ms_grid, ttl, None, "eps", "min_samples",
                     fmt="{:.2f}" if col != "n_clusters" else "{:.0f}", ax=ax)
        ax.set_xticks(range(0, len(eps_grid), 2), [str(v) for v in eps_grid[::2]], fontsize=7)
        # подписи только в «чётных» столбцах для читаемости
        for t in list(ax.texts):
            t.remove()
        plt.colorbar(im, ax=ax)
    plt.tight_layout()
    plt.savefig(RES / "fig_dbscan_heatmaps.png")
    plt.close()
    return grid


def exp_spectral(X, y):
    rows = []
    for nn in [5, 8, 10, 15, 20, 30, 50]:
        for assign in ["kmeans", "discretize"]:
            for seed in range(3):
                sc = SpectralClustering(K_TRUE, affinity="nearest_neighbors", n_neighbors=nn,
                                        assign_labels=assign, random_state=seed)
                rows.append({"affinity": "nearest_neighbors", "param": nn, "assign": assign,
                             "seed": seed, **evaluate(X, sc.fit_predict(X), y)})
    for g in [0.001, 0.003, 0.01, 0.02, 0.05, 0.1]:
        for seed in range(3):
            sc = SpectralClustering(K_TRUE, affinity="rbf", gamma=g, assign_labels="kmeans",
                                    random_state=seed)
            rows.append({"affinity": "rbf", "param": g, "assign": "kmeans", "seed": seed,
                         **evaluate(X, sc.fit_predict(X), y)})
    runs = pd.DataFrame(rows)
    runs.to_csv(RES / "spectral_runs.csv", index=False)
    metric_cols = ["n_clusters", "noise_frac", "ARI", "NMI", "homogeneity", "completeness", "V",
                   "purity", "silhouette", "DBI"]
    summ = runs.groupby(["affinity", "param", "assign"])[metric_cols].mean().reset_index()
    summ.to_csv(RES / "spectral.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for assign, g in summ[summ.affinity == "nearest_neighbors"].groupby("assign"):
        axes[0].plot(g.param, g.ARI, "o-", label=assign)
    axes[0].set_xlabel("n_neighbors")
    axes[0].set_ylabel("ARI")
    axes[0].set_title("Граф ближайших соседей")
    axes[0].legend(title="assign_labels")
    g = summ[summ.affinity == "rbf"]
    axes[1].semilogx(g.param, g.ARI, "o-")
    axes[1].set_xlabel("gamma")
    axes[1].set_ylabel("ARI")
    axes[1].set_title("RBF-ядро")
    plt.tight_layout()
    plt.savefig(RES / "fig_spectral.png")
    plt.close()
    return summ


def exp_affinity(X, y):
    S = -euclidean_distances(X, squared=True)
    offd = S[~np.eye(len(S), dtype=bool)]
    rows = []
    for q in [0, 5, 25, 50]:
        pref = np.percentile(offd, q)
        for damping in [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]:
            ap = AffinityPropagation(damping=damping, preference=pref, max_iter=1000,
                                     convergence_iter=30, random_state=SEED).fit(X)
            c = ap.labels_
            rows.append({"preference_pct": q, "damping": damping,
                         "converged": bool(ap.n_iter_ < 1000), **evaluate(X, c, y)})
    grid = pd.DataFrame(rows)
    grid.to_csv(RES / "affinity_grid.csv", index=False)
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
    for ax, col, ttl in zip(axes, ["n_clusters", "ARI", "silhouette"],
                            ["Число кластеров", "ARI", "Силуэт"]):
        for q, g in grid.groupby("preference_pct"):
            ax.plot(g.damping, g[col], "o-", label=f"{q}-й перцентиль")
        ax.set_xlabel("damping")
        ax.set_ylabel(ttl)
        if col == "n_clusters":
            ax.axhline(K_TRUE, color="gray", ls="--", lw=1)
            ax.set_yscale("log")
            ax.set_yticks([5, 10, 20, 30, 50], ["5", "10", "20", "30", "50"])
            ax.minorticks_off()
            ax.legend(title="preference", fontsize=7)
    plt.tight_layout()
    plt.savefig(RES / "fig_affinity.png")
    plt.close()
    return grid


def exp_pca(X, y):
    pca = PCA().fit(X)
    cum = np.cumsum(pca.explained_variance_ratio_)
    n95 = int(np.searchsorted(cum, 0.95) + 1)
    n90 = int(np.searchsorted(cum, 0.90) + 1)
    plt.figure(figsize=(6, 4))
    plt.plot(range(1, len(cum) + 1), cum, "o-", ms=3)
    plt.axhline(0.95, color="gray", ls="--", lw=1)
    plt.axvline(n95, color="gray", ls="--", lw=1)
    plt.xlabel("Число главных компонент")
    plt.ylabel("Накопленная доля дисперсии")
    plt.title(f"PCA: 95% дисперсии — {n95} компонент")
    plt.tight_layout()
    plt.savefig(RES / "fig_pca.png")
    plt.close()
    rows = []
    for nc in [5, 8, 10, 15, n90, n95, X.shape[1]]:
        Xp = PCA(nc, random_state=SEED).fit_transform(X)
        for alg, c in [("KMeans", KMeans(K_TRUE, n_init=10, random_state=SEED).fit_predict(Xp)),
                       ("Ward", AgglomerativeClustering(K_TRUE).fit_predict(Xp))]:
            rows.append({"компонент": nc, "алгоритм": alg, **evaluate(Xp, c, y)})
    out = pd.DataFrame(rows).drop_duplicates(["компонент", "алгоритм"])
    out.to_csv(RES / "pca_effect.csv", index=False)
    return out, n90, n95


# ===================================================================== итоги
def final_models(X, y, tables):
    """Лучшие конфигурации по внешнему (ARI) и внутреннему (силуэт) критериям."""
    sweep_km, sweep_ag, sweep_gm, grid_db, summ_sp, grid_ap = tables
    out = []

    def add(alg, crit, df, col, cfg_cols):
        d = df.dropna(subset=[col])
        if d.empty:
            return
        r = d.loc[d[col].idxmax()]
        out.append({"алгоритм": alg, "критерий выбора": crit,
                    "параметры": ", ".join(f"{c}={r[c]:.4g}" if isinstance(r[c], (float, np.floating)) else f"{c}={r[c]}"
                                           for c in cfg_cols),
                    **{m: r.get(m, np.nan) for m in ["n_clusters", "noise_frac", "ARI", "NMI", "V",
                                                      "purity", "silhouette", "DBI"]}})

    km = sweep_km.copy()
    ag = sweep_ag[sweep_ag.linkage.isin(["ward", "complete", "average", "single"])]
    gm = sweep_gm.copy()
    ap = grid_ap.copy()
    sp = summ_sp.copy()
    for nm, df, cfg in [("KMeans", km, ["k"]), ("Agglomerative", ag, ["linkage", "k"]),
                        ("GaussianMixture", gm, ["covariance", "k"]),
                        ("DBSCAN", grid_db, ["eps", "min_samples"]),
                        ("AffinityPropagation", ap, ["preference_pct", "damping"])]:
        add(nm, "ARI (внешний)", df, "ARI", cfg)
        add(nm, "силуэт (внутренний)", df, "silhouette", cfg)
    add("SpectralClustering", "ARI (внешний)", sp, "ARI", ["affinity", "param", "assign"])
    add("SpectralClustering", "силуэт (внутренний)", sp, "silhouette", ["affinity", "param", "assign"])
    res = pd.DataFrame(out)
    res.to_csv(RES / "summary_best.csv", index=False)
    return res


def refit_best(X, y, summ_best, tables):
    """Повторно обучает лучшие по ARI модели и возвращает метки для визуализации."""
    sweep_km, sweep_ag, sweep_gm, grid_db, summ_sp, grid_ap = tables
    labels = {}
    b = summ_best[summ_best["критерий выбора"] == "ARI (внешний)"].set_index("алгоритм")
    k = int(sweep_km.loc[sweep_km.ARI.idxmax(), "k"])
    labels["KMeans"] = KMeans(k, n_init=10, random_state=SEED).fit_predict(X)
    r = sweep_ag[sweep_ag.linkage.isin(["ward", "complete", "average", "single"])]
    r = r.loc[r.ARI.idxmax()]
    labels["Agglomerative"] = AgglomerativeClustering(int(r.k), linkage=r.linkage).fit_predict(X)
    r = sweep_gm.loc[sweep_gm.ARI.idxmax()]
    labels["GaussianMixture"] = GaussianMixture(int(r.k), covariance_type=r.covariance, reg_covar=1e-2,
                                                n_init=3, random_state=SEED).fit(X).predict(X)
    r = grid_db.loc[grid_db.ARI.idxmax()]
    labels["DBSCAN"] = DBSCAN(eps=r.eps, min_samples=int(r.min_samples)).fit_predict(X)
    r = summ_sp.loc[summ_sp.ARI.idxmax()]
    if r.affinity == "rbf":
        sp = SpectralClustering(K_TRUE, affinity="rbf", gamma=r.param, random_state=0)
    else:
        sp = SpectralClustering(K_TRUE, affinity="nearest_neighbors", n_neighbors=int(r.param),
                                assign_labels=r.assign, random_state=0)
    labels["SpectralClustering"] = sp.fit_predict(X)
    r = grid_ap.loc[grid_ap.ARI.idxmax()]
    S = -euclidean_distances(X, squared=True)
    pref = np.percentile(S[~np.eye(len(S), dtype=bool)], r.preference_pct)
    labels["AffinityPropagation"] = AffinityPropagation(damping=r.damping, preference=pref,
                                                        max_iter=1000, convergence_iter=30,
                                                        random_state=SEED).fit_predict(X)
    return labels


def k32_table(tables):
    """Сравнение при заданном числе кластеров, равном числу видов (k = 32)."""
    sweep_km, sweep_ag, sweep_gm, grid_db, summ_sp, grid_ap = tables
    cols = ["n_clusters", "noise_frac", "ARI", "NMI", "V", "purity", "silhouette", "DBI"]
    rows = []

    def put(name, cfg, r):
        rows.append({"алгоритм": name, "параметры": cfg, **{c: r[c] for c in cols}})

    put("KMeans", "k=32, n_init=10", sweep_km[sweep_km.k == K_TRUE].iloc[0])
    for link in ["ward", "complete", "average", "single"]:
        r = sweep_ag[(sweep_ag.linkage == link) & (sweep_ag.k == K_TRUE)].iloc[0]
        put("Agglomerative", f"linkage={link}, k=32", r)
    for cov in ["spherical", "diag", "tied", "full"]:
        r = sweep_gm[(sweep_gm.covariance == cov) & (sweep_gm.k == K_TRUE)].iloc[0]
        put("GaussianMixture", f"covariance={cov}, k=32", r)
    sp = summ_sp.loc[summ_sp.ARI.idxmax()]
    put("SpectralClustering", f"{sp.affinity}, param={sp.param:g}, {sp.assign}, k=32", sp)
    for nm, g, cfgf in [("DBSCAN", grid_db, lambda r: f"eps={r.eps:g}, min_samples={int(r.min_samples)}"),
                        ("AffinityPropagation", grid_ap,
                         lambda r: f"preference={int(r.preference_pct)}-й перц., damping={r.damping:g}")]:
        near = g[(g.n_clusters >= 28) & (g.n_clusters <= 36)]
        if len(near):
            r = near.loc[near.ARI.idxmax()]
            put(nm, cfgf(r) + f" (получено {int(r.n_clusters)} кл.)", r)
        else:
            r = g.iloc[(g.n_clusters - K_TRUE).abs().argsort().iloc[0]]
            put(nm, cfgf(r) + f" (ближайшее: {int(r.n_clusters)} кл.)", r)
    out = pd.DataFrame(rows)
    out.to_csv(RES / "summary_k32.csv", index=False)
    return out


def plot_comparison(summ):
    fig, ax = plt.subplots(figsize=(9, 4))
    d = summ[summ["критерий выбора"] == "ARI (внешний)"].set_index("алгоритм")
    m = ["ARI", "NMI", "V", "purity"]
    w = 0.2
    for i, mm in enumerate(m):
        ax.bar(np.arange(len(d)) + (i - 1.5) * w, d[mm], w, label=mm)
    ax.set_xticks(range(len(d)), [a.replace("Clustering", "").replace("Propagation", "Prop.")
                                  for a in d.index], rotation=20)
    ax.set_ylabel("Значение метрики")
    ax.set_title("Лучшие по ARI конфигурации алгоритмов")
    ax.set_ylim(0, 1.12)
    ax.legend(ncol=4, loc="upper left")
    plt.tight_layout()
    plt.savefig(RES / "fig_comparison.png")
    plt.close()


def plot_tsne(X, y_codes, species, labels):
    emb = TSNE(2, perplexity=30, init="pca", random_state=SEED).fit_transform(X)
    pd.DataFrame(emb, columns=["x", "y"]).to_csv(RES / "tsne.csv", index=False)
    mk = ["o", "s", "^", "v", "D", "P", "X", "*"]
    cm = plt.get_cmap("nipy_spectral", K_TRUE)

    def draw(ax, lab, title):
        for i, u in enumerate(sorted(set(lab))):
            idx = lab == u
            if u == -1:
                ax.scatter(emb[idx, 0], emb[idx, 1], c="lightgray", marker="x", s=14, label="шум")
            else:
                ax.scatter(emb[idx, 0], emb[idx, 1], color=cm(i % K_TRUE), marker=mk[i % len(mk)],
                           s=16, linewidths=0)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5.4))
    draw(axes[0], y_codes, "Истинные виды (32)")
    for ax, (name, lab) in zip(axes[1:], labels.items()):
        draw(ax, np.asarray(lab), f"{name}: {len(set(lab) - {-1})} кластеров")
    plt.tight_layout()
    plt.savefig(RES / "fig_tsne.png")
    plt.close()


def plot_contingency(y, species, c, name):
    tab = pd.crosstab(pd.Series(y, name="вид"), pd.Series(c, name="кластер"))
    order = tab.idxmax(axis=1).sort_values(kind="stable").index        # строки группируем по кластерам
    tab = tab.loc[order]
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(tab.to_numpy(), cmap="Blues", aspect="auto")
    ax.set_xticks(range(tab.shape[1]), [str(v) for v in tab.columns], fontsize=7)
    ax.set_yticks(range(tab.shape[0]), [species[i] for i in tab.index], fontsize=7)
    ax.grid(False)
    for i in range(tab.shape[0]):
        for j in range(tab.shape[1]):
            v = tab.iat[i, j]
            if v:
                ax.text(j, i, v, ha="center", va="center", fontsize=6,
                        color="white" if v > 12 else "black")
    ax.set_xlabel("Номер кластера")
    ax.set_ylabel("Вид растения")
    ax.set_title(f"Соответствие кластеров ({name}) видам растений")
    plt.colorbar(im, ax=ax, fraction=0.03)
    plt.tight_layout()
    plt.savefig(RES / "fig_contingency.png")
    plt.close()
    tab.to_csv(RES / "contingency.csv")


def plot_features(df, feats, y):
    Xs = StandardScaler().fit_transform(df[feats])
    # корреляции
    C = np.corrcoef(Xs.T)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    im = ax.imshow(C, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(feats)), feats, rotation=90, fontsize=6)
    ax.set_yticks(range(len(feats)), feats, fontsize=6)
    ax.grid(False)
    plt.colorbar(im, ax=ax, fraction=0.04)
    ax.set_title("Корреляционная матрица признаков")
    plt.tight_layout()
    plt.savefig(RES / "fig_corr.png")
    plt.close()
    # значимость признаков (ANOVA F между видами)
    F, _ = f_classif(Xs, y)
    imp = pd.Series(F, index=feats).sort_values(ascending=False)
    imp.rename("F").to_csv(RES / "feature_F.csv")
    top = imp.head(15)[::-1]
    plt.figure(figsize=(6.5, 5))
    plt.barh(top.index, top.values)
    plt.xlabel("F-статистика (ANOVA по видам)")
    plt.title("15 наиболее различающих виды признаков")
    plt.tight_layout()
    plt.savefig(RES / "fig_feature_F.png")
    plt.close()
    # распределения до и после масштабирования
    show = ["rel_area", "aspect_pca", "solidity", "circularity", "mean_L", "mean_a"]
    fig, axes = plt.subplots(2, len(show), figsize=(15, 4.6))
    Z = pd.DataFrame(Xs, columns=feats)
    for j, f in enumerate(show):
        axes[0, j].hist(df[f], bins=30, color="#4c72b0")
        axes[0, j].set_title(f, fontsize=9)
        axes[1, j].hist(Z[f], bins=30, color="#dd8452")
    axes[0, 0].set_ylabel("исходные")
    axes[1, 0].set_ylabel("после StandardScaler")
    plt.tight_layout()
    plt.savefig(RES / "fig_scaling.png")
    plt.close()
    df[feats].describe().T.to_csv(RES / "feature_stats.csv")


# ===================================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true", help="заново извлечь признаки")
    args = ap.parse_args()
    RES.mkdir(exist_ok=True)

    df = load_features(args.rebuild)
    species = sorted(df.species.unique())
    y = df.species.map({s: i for i, s in enumerate(species)}).to_numpy()
    feats = SHAPE + COLOUR + TEXTURE
    print(f"Объектов: {len(df)}, видов: {len(species)}, признаков: {len(feats)}")
    if args.rebuild or not (RES / "fig_segmentation.png").exists():
        save_segmentation_figure()
    df.groupby("species").size().rename("n").to_csv(RES / "class_sizes.csv")

    plot_features(df, feats, y)
    print("1. Масштабирование"); print(exp_scalers(df, feats, y).round(3).to_string())
    X = StandardScaler().fit_transform(df[feats])
    print("2. Группы признаков"); print(exp_feature_groups(df, y).round(3).iloc[:, :11].to_string())
    pca_tab, n90, n95 = exp_pca(X, y)
    print("PCA:", n90, n95); print(pca_tab.round(3).to_string())

    sweep_km, km_init = exp_kmeans(X, y)
    print("KMeans k=32:\n", sweep_km[sweep_km.k == K_TRUE].round(3).to_string()); print(km_init.round(3).to_string())
    sweep_ag = exp_agglomerative(X, y)
    sweep_gm = exp_gmm(X, y)
    grid_db = exp_dbscan(X, y)
    summ_sp = exp_spectral(X, y)
    grid_ap = exp_affinity(X, y)
    tables = (sweep_km, sweep_ag, sweep_gm, grid_db, summ_sp, grid_ap)

    summ = final_models(X, y, tables)
    pd.set_option("display.width", 250)
    print(summ.round(3).to_string())
    plot_comparison(summ)
    print(k32_table(tables).round(3).to_string())
    labels = refit_best(X, y, summ, tables)
    pd.DataFrame({k: v for k, v in labels.items()}).assign(species=df.species).to_csv(
        RES / "best_labels.csv", index=False)
    best_alg = summ[summ["критерий выбора"] == "ARI (внешний)"].sort_values("ARI").iloc[-1]["алгоритм"]
    print("Лучший по ARI:", best_alg)
    second = {k: v for k, v in labels.items() if k in [best_alg, "KMeans"]}
    if len(second) < 2:
        second["Agglomerative"] = labels["Agglomerative"]
    plot_tsne(X, y, species, dict(list(second.items())[:2]))
    plot_contingency(y, species, labels[best_alg], best_alg)


if __name__ == "__main__":
    main()
