"""Лабораторная работа №4. Основы нейронных сетей.

Вариант 22: набор данных Indoor User Movement Prediction from RSS data (UCI).
Задача бинарной классификации: по временному ряду уровней радиосигнала (RSS) от
4 датчиков определить, приведёт ли траектория пользователя к смене помещения
(класс +1) или нет (класс -1).

Шаги работы:
1. Преобразование последовательностей разной длины в вектор признаков фиксированной длины.
2. Собственное разбиение на обучающую, валидационную и тестовую выборки (60/20/20).
3. Масштабирование признаков (StandardScaler, обучается только на обучающей выборке).
4. Обучение двух моделей scikit-learn: Perceptron и MLPClassifier.
5. Эксперименты по подбору коэффициента обучения, параметра регуляризации
   и функции оптимизации (по валидационной выборке).
6. Итоговая проверка точности лучших моделей на тестовой выборке.

Запуск:  python lab04.py     (≈ 3-5 минут, рисунки и таблицы сохраняются в results/)
"""
import itertools
import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "MovementAAL"
RESULTS_DIR = BASE_DIR / "results"

SEED = 22                    # номер варианта: разбиение воспроизводимо
N_SEEDS_PERCEPTRON = 10      # число запусков с разной случайностью (перцептрон нестабилен)
N_SEEDS_MLP = 5              # то же для MLP (инициализация весов)
MLP_MAX_ITER = 500


#данные и признаки
def load_data():
    """Читает последовательности RSS, метки классов и группы окружений."""
    def read_pairs(path):
        return pd.read_csv(path, skipinitialspace=True, header=0).iloc[:, 1].to_numpy()

    labels = read_pairs(DATA_DIR / "dataset" / "MovementAAL_target.csv")
    groups = read_pairs(DATA_DIR / "groups" / "MovementAAL_DatasetGroup.csv")
    sequences = [pd.read_csv(DATA_DIR / "dataset" / f"MovementAAL_RSS_{i}.csv").to_numpy()
                 for i in range(1, len(labels) + 1)]
    return sequences, labels, groups


FEATURE_STATS = ["mean", "std", "min", "max", "median", "first", "last", "delta"]


def extract_features(seq):
    """Шаг 1. Статистики каждого из 4 каналов + длина последовательности (33 признака)."""
    feats = []
    for j in range(seq.shape[1]):
        x = seq[:, j]
        feats += [x.mean(), x.std(), x.min(), x.max(), np.median(x), x[0], x[-1], x[-1] - x[0]]
    feats.append(len(seq))
    return feats


FEATURE_NAMES = [f"a{j + 1}_{s}" for j in range(4) for s in FEATURE_STATS] + ["n_steps"]


def split_manual(labels, groups, seed=SEED, fractions=(0.6, 0.2, 0.2)):
    """Шаг 2. Собственное разбиение на train/validation/test без функций sklearn.

    Внутри каждой комбинации (группа окружения, класс) индексы перемешиваются
    и делятся в заданных пропорциях, поэтому доли классов и окружений сохраняются.
    """
    rng = np.random.RandomState(seed)
    key = groups * 10 + (labels > 0)
    train, val, test = [], [], []
    for k in np.unique(key):
        idx = rng.permutation(np.where(key == k)[0])
        a = int(round(len(idx) * fractions[0]))
        b = int(round(len(idx) * (fractions[0] + fractions[1])))
        train += list(idx[:a])
        val += list(idx[a:b])
        test += list(idx[b:])
    return np.array(sorted(train)), np.array(sorted(val)), np.array(sorted(test))


def wilson_interval(p, n, z=1.96):
    """95 %-й доверительный интервал Уилсона для доли p при n наблюдениях."""
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


# вспомогательные функции
def make_perceptron(seed, **params):
    return Perceptron(random_state=seed, **params)


def make_mlp(seed, **params):
    params.setdefault("max_iter", MLP_MAX_ITER)
    return MLPClassifier(random_state=seed, **params)


def run_config(factory, params, n_seeds, Xtr, ytr, Xva, yva):
    """Обучает модель с одними параметрами для нескольких seed; возвращает среднее и std."""
    tr, va = [], []
    for seed in range(n_seeds):
        model = factory(seed, **params).fit(Xtr, ytr)
        tr.append(model.score(Xtr, ytr))
        va.append(model.score(Xva, yva))
    return {"train_mean": np.mean(tr), "train_std": np.std(tr),
            "val_mean": np.mean(va), "val_std": np.std(va)}


def sweep(factory, base, name, values, n_seeds, data, extra=None):
    """Меняет один параметр, остальные фиксированы; возвращает таблицу результатов."""
    rows = []
    for v in values:
        params = {**base, name: v}
        rows.append({name: v, **(extra or {}), **run_config(factory, params, n_seeds, *data)})
    return pd.DataFrame(rows)


def line_band(ax, x, mean, std, label, **kw):
    ax.plot(x, mean, label=label, **kw)
    ax.fill_between(x, np.array(mean) - np.array(std), np.array(mean) + np.array(std),
                    alpha=0.15, color=kw.get("color"))


def save_fig(fig, name):
    fig.savefig(RESULTS_DIR / name, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  рисунок сохранён: results/{name}")


# эксперименты
def plot_examples(sequences, labels):
    """Примеры временных рядов двух классов."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, cls, title in zip(axes, (1, -1), ("Смена помещения (класс +1)", "Помещение не меняется (класс −1)")):
        i = int(np.where(labels == cls)[0][3])
        for j in range(4):
            ax.plot(sequences[i][:, j], label=f"датчик {j + 1}")
        ax.set_title(f"{title}\nпоследовательность № {i + 1}", fontsize=10)
        ax.set_xlabel("Шаг времени (8 Гц)")
        ax.grid(True)
    axes[0].set_ylabel("RSS (нормированный)")
    axes[0].legend(loc="best", fontsize=8)
    save_fig(fig, "fig_examples.png")


def experiments_perceptron(data):
    print("\n=== Perceptron: эксперименты ===")
    n = N_SEEDS_PERCEPTRON
    # 1. коэффициент обучения eta0 (при двух значениях alpha: слабая и заметная регуляризация)
    # (по умолчанию у Perceptron penalty=None и alpha игнорируется, поэтому штраф l2 задаём явно)
    etas = np.logspace(-4, 1, 11)
    eta_tables = []
    for alpha in (1e-4, 3e-2):
        t = sweep(make_perceptron, {"penalty": "l2", "alpha": alpha}, "eta0", etas, n, data, extra={"alpha": alpha})
        eta_tables.append(t)
        print(f"  alpha = {alpha:g}: val по eta0 = {np.round(t['val_mean'].to_numpy(), 3)}")
    eta_df = pd.concat(eta_tables)
    eta_df.to_csv(RESULTS_DIR / "perceptron_eta0.csv", index=False, float_format="%.5f")

    fig, ax = plt.subplots(figsize=(7, 4.6))
    for (alpha, t), color in zip(eta_df.groupby("alpha"), ("tab:blue", "tab:orange")):
        line_band(ax, t["eta0"], t["val_mean"], t["val_std"], f"валидация, α = {alpha:g}", color=color, marker="s")
        ax.plot(t["eta0"], t["train_mean"], "--", color=color, marker="o", label=f"обучение, α = {alpha:g}")
    ax.set_xscale("log")
    ax.set_xlabel("Коэффициент обучения eta0 (лог. шкала)")
    ax.set_ylabel("Точность")
    ax.set_title("Perceptron: влияние коэффициента обучения")
    ax.legend(fontsize=8)
    ax.grid(True)
    save_fig(fig, "fig_perceptron_eta0.png")

    # 2. параметр регуляризации alpha для трёх типов штрафа
    alphas = np.logspace(-6, 0, 13)
    alpha_tables = []
    for penalty in ("l2", "l1", "elasticnet"):
        t = sweep(make_perceptron, {"penalty": penalty}, "alpha", alphas, n, data, extra={"penalty": penalty})
        alpha_tables.append(t)
    alpha_df = pd.concat(alpha_tables)
    alpha_df.to_csv(RESULTS_DIR / "perceptron_alpha.csv", index=False, float_format="%.5f")
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for (pen, t), color in zip(alpha_df.groupby("penalty", sort=False), ("tab:blue", "tab:green", "tab:red")):
        line_band(ax, t["alpha"], t["val_mean"], t["val_std"], f"валидация, {pen}", color=color, marker="s")
    l2 = alpha_df[alpha_df["penalty"] == "l2"]
    ax.plot(l2["alpha"], l2["train_mean"], "--", color="tab:blue", marker="o", label="обучение, l2")
    ax.set_xscale("log")
    ax.set_xlabel("Параметр регуляризации α (лог. шкала)")
    ax.set_ylabel("Точность")
    ax.set_title("Perceptron: влияние регуляризации")
    ax.legend(fontsize=8)
    ax.grid(True)
    save_fig(fig, "fig_perceptron_alpha.png")

    # 3. совместный перебор (penalty x eta0 x alpha)
    rows = []
    for penalty, eta0, alpha in itertools.product(("l2", "l1", "elasticnet"),
                                                  (1e-4, 1e-3, 1e-2, 1e-1, 1.0),
                                                  np.logspace(-6, -1, 6)):
        params = {"penalty": penalty, "eta0": eta0, "alpha": alpha}
        rows.append({**params, **run_config(make_perceptron, params, n, *data)})
    grid = pd.DataFrame(rows).sort_values("val_mean", ascending=False).reset_index(drop=True)
    grid.to_csv(RESULTS_DIR / "perceptron_grid.csv", index=False, float_format="%.5f")
    best = grid.iloc[0]
    print(f"  лучшие параметры: penalty = {best['penalty']}, eta0 = {best['eta0']:g}, "
          f"alpha = {best['alpha']:.3g}, val = {best['val_mean']:.4f}")
    return {"penalty": best["penalty"], "eta0": float(best["eta0"]), "alpha": float(best["alpha"])}, grid


def experiments_mlp(data):
    print("\n=== MLPClassifier: эксперименты ===")
    n = N_SEEDS_MLP
    # 1. функция оптимизации и коэффициент обучения
    lrs = np.array([1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1])
    lr_tables = []
    for solver in ("sgd", "adam"):
        t = sweep(make_mlp, {"solver": solver}, "learning_rate_init", lrs, n, data, extra={"solver": solver})
        lr_tables.append(t)
        print(f"  {solver}: val по lr = {np.round(t['val_mean'].to_numpy(), 3)}")
    lbfgs = run_config(make_mlp, {"solver": "lbfgs"}, n, *data)
    print(f"  lbfgs: val = {lbfgs['val_mean']:.3f}")
    lr_df = pd.concat(lr_tables)
    lr_df.to_csv(RESULTS_DIR / "mlp_solver_lr.csv", index=False, float_format="%.5f")
    pd.DataFrame([lbfgs]).to_csv(RESULTS_DIR / "mlp_lbfgs.csv", index=False, float_format="%.5f")

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for (solver, t), color in zip(lr_df.groupby("solver"), ("tab:blue", "tab:orange")):
        line_band(ax, t["learning_rate_init"], t["val_mean"], t["val_std"], f"{solver}: валидация", color=color, marker="s")
        ax.plot(t["learning_rate_init"], t["train_mean"], "--", color=color, marker="o", label=f"{solver}: обучение")
    ax.axhline(lbfgs["val_mean"], color="tab:green", ls=":", label=f"lbfgs: валидация ({lbfgs['val_mean']:.3f})")
    ax.set_xscale("log")
    ax.set_xlabel("Начальный коэффициент обучения (лог. шкала)")
    ax.set_ylabel("Точность")
    ax.set_title("MLPClassifier: функция оптимизации и коэффициент обучения")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(True)
    save_fig(fig, "fig_mlp_solver_lr.png")

    # 2. кривые потерь
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for solver, lr, style in (("sgd", 1e-3, "tab:blue"), ("sgd", 1e-2, "tab:cyan"),
                              ("adam", 1e-3, "tab:orange"), ("adam", 1e-2, "tab:red")):
        m = make_mlp(0, solver=solver, learning_rate_init=lr).fit(data[0], data[1])
        ax.plot(m.loss_curve_, color=style, label=f"{solver}, lr = {lr:g} ({m.n_iter_} эпох)")
    ax.set_yscale("log")
    ax.set_xlabel("Эпоха")
    ax.set_ylabel("Функция потерь (лог. шкала)")
    ax.set_title("Кривые обучения MLP на обучающей выборке")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.5)
    save_fig(fig, "fig_mlp_loss.png")

    # 3. параметр регуляризации alpha (L2) для трёх оптимизаторов
    alphas = np.logspace(-6, 1, 15)
    alpha_tables = []
    for solver in ("sgd", "adam", "lbfgs"):
        alpha_tables.append(sweep(make_mlp, {"solver": solver}, "alpha", alphas, n, data, extra={"solver": solver}))
    alpha_df = pd.concat(alpha_tables)
    alpha_df.to_csv(RESULTS_DIR / "mlp_alpha.csv", index=False, float_format="%.5f")
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for (solver, t), color in zip(alpha_df.groupby("solver", sort=False), ("tab:blue", "tab:orange", "tab:green")):
        line_band(ax, t["alpha"], t["val_mean"], t["val_std"], f"{solver}: валидация", color=color, marker="s")
    ad = alpha_df[alpha_df["solver"] == "adam"]
    ax.plot(ad["alpha"], ad["train_mean"], "--", color="tab:orange", marker="o", label="adam: обучение")
    ax.set_xscale("log")
    ax.set_xlabel("Параметр регуляризации α (L2, лог. шкала)")
    ax.set_ylabel("Точность")
    ax.set_title("MLPClassifier: влияние регуляризации")
    ax.legend(fontsize=8, loc="lower left")
    ax.grid(True)
    save_fig(fig, "fig_mlp_alpha.png")

    # 4. совместный перебор (solver x lr x alpha)
    grid_alphas = np.logspace(-5, 0, 6)
    rows = []
    for solver, lr, alpha in itertools.product(("sgd", "adam"), lrs, grid_alphas):
        params = {"solver": solver, "learning_rate_init": lr, "alpha": alpha}
        rows.append({**params, **run_config(make_mlp, params, n, *data)})
    for alpha in grid_alphas:
        params = {"solver": "lbfgs", "alpha": alpha}
        rows.append({**params, "learning_rate_init": np.nan, **run_config(make_mlp, params, n, *data)})
    grid = pd.DataFrame(rows).sort_values("val_mean", ascending=False).reset_index(drop=True)
    grid.to_csv(RESULTS_DIR / "mlp_grid.csv", index=False, float_format="%.5f")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, solver in zip(axes, ("sgd", "adam")):
        sub = grid[grid["solver"] == solver]
        mat = sub.pivot(index="learning_rate_init", columns="alpha", values="val_mean").sort_index()
        im = ax.imshow(mat.values, origin="lower", cmap="viridis", vmin=0.5, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(mat.columns)))
        ax.set_xticklabels([f"{a:.0e}" for a in mat.columns], fontsize=8)
        ax.set_yticks(range(len(mat.index)))
        ax.set_yticklabels([f"{v:g}" for v in mat.index], fontsize=8)
        for (i, j), v in np.ndenumerate(mat.values):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v < 0.8 else "black")
        ax.set_xlabel("α")
        ax.set_ylabel("learning_rate_init")
        ax.set_title(f"{solver}: точность на валидации")
    fig.colorbar(im, ax=axes, shrink=0.8)
    save_fig(fig, "fig_mlp_heatmap.png")

    best = grid.iloc[0]
    best_params = {"solver": best["solver"], "alpha": float(best["alpha"])}
    if best["solver"] != "lbfgs":
        best_params["learning_rate_init"] = float(best["learning_rate_init"])
    print(f"  лучшие параметры: {best_params}, val = {best['val_mean']:.4f}")

    # 5. архитектура (при найденных лучших параметрах)
    arch_rows = []
    for hidden in ((5,), (10,), (50,), (100,), (50, 50), (100, 50)):
        r = run_config(make_mlp, {**best_params, "hidden_layer_sizes": hidden}, n, *data)
        arch_rows.append({"hidden_layer_sizes": str(hidden), **r})
        print(f"  слои {hidden}: val = {r['val_mean']:.4f}")
    arch = pd.DataFrame(arch_rows)
    arch.to_csv(RESULTS_DIR / "mlp_architecture.csv", index=False, float_format="%.5f")
    return best_params, grid, arch


# итоговая оценка
def final_evaluation(X, y, splits, best_perc, best_mlp):
    print("\n=== Итоговая проверка на тестовой выборке ===")
    tr, va, te = splits
    tv = np.concatenate([tr, va])
    scaler = StandardScaler().fit(X[tv])              # итоговые модели обучаем на train + validation
    Xtv, Xte = scaler.transform(X[tv]), scaler.transform(X[te])
    ytv, yte = y[tv], y[te]

    models = {
        "Базовая (мажоритарный класс)": (lambda s: DummyClassifier(strategy="most_frequent"), 1),
        "Perceptron, параметры по умолчанию": (lambda s: make_perceptron(s), N_SEEDS_PERCEPTRON),
        "Perceptron, подобранные параметры": (lambda s: make_perceptron(s, **best_perc), N_SEEDS_PERCEPTRON),
        "MLPClassifier, параметры по умолчанию": (lambda s: make_mlp(s), N_SEEDS_MLP),
        "MLPClassifier, подобранные параметры": (lambda s: make_mlp(s, **best_mlp), N_SEEDS_MLP),
    }
    rows, cms = [], {}
    for name, (factory, n_seeds) in models.items():
        accs, precs, recs, f1s = [], [], [], []
        for seed in range(n_seeds):
            pred = factory(seed).fit(Xtv, ytv).predict(Xte)
            accs.append(accuracy_score(yte, pred))
            precs.append(precision_score(yte, pred, zero_division=0))
            recs.append(recall_score(yte, pred))
            f1s.append(f1_score(yte, pred))
            if seed == 0:
                cms[name] = confusion_matrix(yte, pred, labels=[-1, 1])
        lo, hi = wilson_interval(float(np.mean(accs)), len(yte))
        rows.append({"model": name, "accuracy": np.mean(accs), "accuracy_std": np.std(accs),
                     "ci_low": lo, "ci_high": hi, "precision": np.mean(precs),
                     "recall": np.mean(recs), "f1": np.mean(f1s), "n_runs": n_seeds})
        print(f"  {name}: accuracy = {np.mean(accs):.4f} ± {np.std(accs):.4f}, F1 = {np.mean(f1s):.4f}")
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS_DIR / "final_test_metrics.csv", index=False, float_format="%.5f")

    # матрицы ошибок для подобранных моделей (запуск seed = 0)
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, name in zip(axes, ("Perceptron, подобранные параметры", "MLPClassifier, подобранные параметры")):
        cm = cms[name]
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", fontsize=14,
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["−1", "+1"])
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["−1", "+1"])
        ax.set_xlabel("Предсказанный класс")
        ax.set_ylabel("Фактический класс")
        ax.set_title(name.split(",")[0])
    save_fig(fig, "fig_confusion.png")
    pd.DataFrame({k: v.ravel() for k, v in cms.items()},
                 index=["TN", "FP", "FN", "TP"]).T.to_csv(RESULTS_DIR / "confusion_matrices.csv")
    return result


def environment_check(X, y, groups, best_perc, best_mlp):
    """Дополнительная проверка: обучение на окружениях 1 и 2, тест на окружении 3."""
    print("\n=== Обобщение на новое окружение (обучение: группы 1-2, тест: группа 3) ===")
    train, test = np.where(groups != 3)[0], np.where(groups == 3)[0]
    scaler = StandardScaler().fit(X[train])
    Xtr, Xte = scaler.transform(X[train]), scaler.transform(X[test])
    rows = []
    for name, factory, n_seeds in (
            ("Perceptron, по умолчанию", lambda s: make_perceptron(s), N_SEEDS_PERCEPTRON),
            ("Perceptron, подобранные", lambda s: make_perceptron(s, **best_perc), N_SEEDS_PERCEPTRON),
            ("MLPClassifier, по умолчанию", lambda s: make_mlp(s), N_SEEDS_MLP),
            ("MLPClassifier, подобранные", lambda s: make_mlp(s, **best_mlp), N_SEEDS_MLP)):
        accs = [factory(s).fit(Xtr, y[train]).score(Xte, y[test]) for s in range(n_seeds)]
        rows.append({"model": name, "accuracy": np.mean(accs), "accuracy_std": np.std(accs),
                     "n_train": len(train), "n_test": len(test)})
        print(f"  {name}: accuracy = {np.mean(accs):.4f} ± {np.std(accs):.4f}")
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "environment_check.csv", index=False, float_format="%.5f")


def solver_timing(data):
    """Время обучения и число эпох для разных оптимизаторов (параметры по умолчанию)."""
    rows = []
    for solver in ("sgd", "adam", "lbfgs"):
        times, iters = [], []
        for seed in range(N_SEEDS_MLP):
            t0 = time.perf_counter()
            m = make_mlp(seed, solver=solver).fit(data[0], data[1])
            times.append(time.perf_counter() - t0)
            iters.append(m.n_iter_)
        rows.append({"solver": solver, "time_s": np.mean(times), "n_iter": np.mean(iters)})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "mlp_solver_timing.csv", index=False, float_format="%.4f")
    print("\nВремя обучения (с) и число эпох по оптимизаторам:")
    print(df.to_string(index=False))


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    sequences, labels, groups = load_data()
    print(f"Последовательностей: {len(sequences)}, шагов всего: {sum(len(s) for s in sequences)}, "
          f"длина от {min(len(s) for s in sequences)} до {max(len(s) for s in sequences)}")
    print(f"Классы: {dict(zip(*np.unique(labels, return_counts=True)))}; "
          f"окружения: {dict(zip(*np.unique(groups, return_counts=True)))}")

    X = np.array([extract_features(s) for s in sequences])
    feat_df = pd.DataFrame(X, columns=FEATURE_NAMES)
    feat_df.insert(0, "sequence_id", np.arange(1, len(X) + 1))
    feat_df["group"] = groups
    feat_df["label"] = labels
    feat_df.to_csv(BASE_DIR / "features.csv", index=False, float_format="%.6f")
    print(f"Матрица признаков: {X.shape} -> features.csv")
    plot_examples(sequences, labels)

    tr, va, te = split_manual(labels, groups)
    print(f"Разбиение: обучающая {len(tr)}, валидационная {len(va)}, тестовая {len(te)}")
    scaler = StandardScaler().fit(X[tr])                          # шаг 3: масштабирование
    data = (scaler.transform(X[tr]), labels[tr], scaler.transform(X[va]), labels[va])

    best_perc, perc_grid = experiments_perceptron(data)
    best_mlp, mlp_grid, _ = experiments_mlp(data)
    solver_timing(data)
    final_evaluation(X, labels, (tr, va, te), best_perc, best_mlp)
    environment_check(X, labels, groups, best_perc, best_mlp)
    pd.DataFrame([{"model": "Perceptron", **best_perc}, {"model": "MLPClassifier", **best_mlp}]
                 ).to_csv(RESULTS_DIR / "best_params.csv", index=False)


if __name__ == "__main__":
    main()
