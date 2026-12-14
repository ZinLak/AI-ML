"""Лабораторная работа №3. Линейная регрессия.

Вариант 22: набор данных Combined Cycle Power Plant (UCI Machine Learning Repository).
Признаки: AT (температура, °C), V (вакуум в выхлопе, см рт. ст.),
AP (давление, мбар), RH (относительная влажность, %).
Целевая переменная: PE (выходная электрическая мощность, МВт).

Шаги работы:
1. Собственная функция разбиения выборки на обучающую и тестовую.
2. Обучение линейной регрессии (scikit-learn) на обучающей выборке.
3. Оценка точности на тестовой выборке.
4. Полиномиальная регрессия, графики точности от степени полинома.
5. Регуляризация (Ridge, Lasso), графики точности от коэффициента регуляризации.

Запуск:
    python lab03.py              # с показом окон matplotlib
    python lab03.py --no-show    # только сохранить рисунки и таблицы
"""
import argparse
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "CCPP.csv"
RESULTS_DIR = BASE_DIR / "results"

FEATURES = ["AT", "V", "AP", "RH"]
TARGET = "PE"
RANDOM_SEED = 22          # номер варианта: результат воспроизводим
TEST_SIZE = 0.2           # доля тестовой выборки
DEGREES = range(1, 13)    # степени полинома для шага 4
REG_DEGREE = 10           # степень полинома, на которой изучаем регуляризацию
RIDGE_ALPHAS = np.logspace(-4, 4, 17)
LASSO_ALPHAS = np.logspace(-4, 1, 11)

# Lasso на ~1000 признаках сходится медленно; ослабленный допуск (tol=1e-3)
# даёт достаточную точность, предупреждения о сходимости скрываем.
warnings.filterwarnings("ignore", category=ConvergenceWarning)


#вспомогательное
def train_test_split_manual(X, y, test_size=0.2, seed=0):
    """Шаг 1. Собственное разбиение выборки (без train_test_split из sklearn).

    Индексы строк случайно перемешиваются (воспроизводимо, по seed),
    первые (1 - test_size) строк идут в обучающую выборку, остальные - в тестовую.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size должен быть в интервале (0, 1)")
    rng = np.random.RandomState(seed)
    indices = rng.permutation(len(X))
    n_train = int(round(len(X) * (1 - test_size)))
    train_idx, test_idx = indices[:n_train], indices[n_train:]
    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def evaluate(y_true, y_pred):
    """Метрики качества регрессии: R2, MSE, RMSE, MAE."""
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": r2_score(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": mean_absolute_error(y_true, y_pred),
    }


def save_fig(fig, name):
    path = RESULTS_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  рисунок сохранён: results/{name}")


# - шаги работы
def step_data():
    df = pd.read_csv(DATA_FILE)
    print("=== Данные ===")
    print(f"Размер: {df.shape[0]} строк, {df.shape[1]} столбцов")
    print(f"Пропусков: {int(df.isna().sum().sum())}, полных дубликатов строк: {int(df.duplicated().sum())}")
    desc = df.describe().T[["mean", "std", "min", "max"]]
    print(desc.round(3).to_string())
    desc.to_csv(RESULTS_DIR / "data_description.csv", float_format="%.4f")
    return df


def step_linear(X_train, X_test, y_train, y_test):
    """Шаги 2-3. Линейная регрессия и оценка точности."""
    print("\n=== Линейная регрессия ===")
    model = LinearRegression().fit(X_train, y_train)
    print(f"Свободный член: {model.intercept_:.4f}")
    for name, coef in zip(FEATURES, model.coef_):
        print(f"  коэффициент при {name}: {coef:+.4f}")

    train_m = evaluate(y_train, model.predict(X_train))
    test_m = evaluate(y_test, model.predict(X_test))
    table = pd.DataFrame({"train": train_m, "test": test_m}).T
    print(table.round(4).to_string())
    table.to_csv(RESULTS_DIR / "linear_metrics.csv", float_format="%.6f")

    y_pred = model.predict(X_test)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.scatter(y_test, y_pred, s=8, alpha=0.4)
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "r--", label="идеальное предсказание")
    ax.set_xlabel("Фактическое PE, МВт")
    ax.set_ylabel("Предсказанное PE, МВт")
    ax.set_title(f"Линейная регрессия, тест (R² = {test_m['R2']:.4f})")
    ax.legend()
    ax.grid(True)
    save_fig(fig, "fig_linear_pred.png")
    return model, train_m, test_m

"""Масштабирование -> полиномиальные признаки -> масштабирование -> МНК."""
def make_poly_model(degree):
    return make_pipeline(StandardScaler(),
                         PolynomialFeatures(degree, include_bias=False),
                         StandardScaler(),
                         LinearRegression())


def step_polynomial(X_train, X_test, y_train, y_test):
    """Шаг 4. Зависимость точности от степени полинома."""
    print("\n=== Полиномиальная регрессия ===")
    rows = []
    for degree in DEGREES:
        model = make_poly_model(degree).fit(X_train, y_train)
        tr = evaluate(y_train, model.predict(X_train))
        te = evaluate(y_test, model.predict(X_test))
        n_feat = model[1].n_output_features_
        rows.append({"degree": degree, "n_features": n_feat,
                     "R2_train": tr["R2"], "R2_test": te["R2"],
                     "RMSE_train": tr["RMSE"], "RMSE_test": te["RMSE"]})
        print(f"  степень {degree:2d}: признаков {n_feat:5d}  "
              f"R2 train = {tr['R2']:.4f}, test = {te['R2']:.4f}  "
              f"RMSE train = {tr['RMSE']:.3f}, test = {te['RMSE']:.3f}")
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "poly_degree.csv", index=False, float_format="%.6f")

    best = res.loc[res["R2_test"].idxmax()]
    print(f"Лучшая степень по R2 на тесте: {int(best['degree'])} "
          f"(R2 test = {best['R2_test']:.4f})")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(res["degree"], res["R2_train"], "o-", label="обучающая выборка")
    axes[0].plot(res["degree"], res["R2_test"], "s-", label="тестовая выборка")
    axes[0].axvline(best["degree"], color="gray", ls=":", label=f"лучшая степень = {int(best['degree'])}")
    axes[0].set_xlabel("Степень полинома")
    axes[0].set_ylabel("R²")
    axes[0].set_title("Точность (R²) от степени полинома")
    axes[0].set_xticks(list(DEGREES))
    axes[0].legend()
    axes[0].grid(True)

    axes[1].semilogy(res["degree"], res["RMSE_train"], "o-", label="обучающая выборка")
    axes[1].semilogy(res["degree"], res["RMSE_test"], "s-", label="тестовая выборка")
    axes[1].axvline(best["degree"], color="gray", ls=":")
    axes[1].set_xlabel("Степень полинома")
    axes[1].set_ylabel("RMSE, МВт (лог. шкала)")
    axes[1].set_title("Ошибка (RMSE) от степени полинома")
    axes[1].set_xticks(list(DEGREES))
    axes[1].legend()
    axes[1].grid(True, which="major")
    axes[1].grid(True, which="minor", alpha=0.2, linewidth=0.5)
    fig.tight_layout()
    save_fig(fig, "fig_poly_degree.png")
    return res, int(best["degree"])


def step_regularization(X_train, X_test, y_train, y_test):
    """Шаг 5. Ridge и Lasso на полиноме степени REG_DEGREE."""
    print(f"\n=== Регуляризация (полином степени {REG_DEGREE}) ===")
    prep = make_pipeline(StandardScaler(),
                         PolynomialFeatures(REG_DEGREE, include_bias=False),
                         StandardScaler()).fit(X_train)
    P_train, P_test = prep.transform(X_train), prep.transform(X_test)
    print(f"Число признаков: {P_train.shape[1]}")

    def scan(model_cls, alphas, **kwargs):
        out = []
        for alpha in alphas:
            model = model_cls(alpha=alpha, **kwargs).fit(P_train, y_train)
            tr = evaluate(y_train, model.predict(P_train))
            te = evaluate(y_test, model.predict(P_test))
            out.append({"alpha": alpha, "R2_train": tr["R2"], "R2_test": te["R2"],
                        "RMSE_train": tr["RMSE"], "RMSE_test": te["RMSE"],
                        "nonzero_coefs": int(np.count_nonzero(model.coef_))})
            print(f"  alpha = {alpha:9.4g}: R2 train = {tr['R2']:.4f}, "
                  f"test = {te['R2']:.4f}, ненулевых коэф. = {out[-1]['nonzero_coefs']}",
                  flush=True)
        return pd.DataFrame(out)

    print("Ridge (L2):")
    ridge = scan(Ridge, RIDGE_ALPHAS)
    print("Lasso (L1):")
    lasso = scan(Lasso, LASSO_ALPHAS, max_iter=5000, tol=1e-3)
    ridge.to_csv(RESULTS_DIR / "ridge_alpha.csv", index=False, float_format="%.6f")
    lasso.to_csv(RESULTS_DIR / "lasso_alpha.csv", index=False, float_format="%.6f")

    # Базовая точка: тот же полином без регуляризации
    base = make_poly_model(REG_DEGREE).fit(X_train, y_train)
    base_tr = evaluate(y_train, base.predict(X_train))
    base_te = evaluate(y_test, base.predict(X_test))

    best_ridge = ridge.loc[ridge["R2_test"].idxmax()]
    best_lasso = lasso.loc[lasso["R2_test"].idxmax()]
    print(f"Лучший alpha Ridge: {best_ridge['alpha']:.4g} (R2 test = {best_ridge['R2_test']:.4f})")
    print(f"Лучший alpha Lasso: {best_lasso['alpha']:.4g} (R2 test = {best_lasso['R2_test']:.4f}, "
          f"ненулевых коэф. = {int(best_lasso['nonzero_coefs'])})")

    for data, title, name in ((ridge, "Ridge (L2-регуляризация)", "fig_ridge.png"),
                              (lasso, "Lasso (L1-регуляризация)", "fig_lasso.png")):
        best = data.loc[data["R2_test"].idxmax()]
        fig, ax = plt.subplots(figsize=(7, 4.8))
        ax.semilogx(data["alpha"], data["R2_train"], "o-", label="обучающая выборка")
        ax.semilogx(data["alpha"], data["R2_test"], "s-", label="тестовая выборка")
        ax.axhline(base_te["R2"], color="tab:red", ls="--", lw=1,
                   label=f"без регуляризации, тест (R² = {base_te['R2']:.3f})")
        ax.axvline(best["alpha"], color="gray", ls=":",
                   label=f"лучшее α = {best['alpha']:.3g}")
        ax.set_ylim(0.5, 1.0)
        ax.set_xlabel("Коэффициент регуляризации α (лог. шкала)")
        ax.set_ylabel("R²")
        ax.set_title(f"{title}, полином степени {REG_DEGREE}")
        ax.legend(loc="lower left")
        ax.grid(True, which="major")
        ax.grid(True, which="minor", alpha=0.2, linewidth=0.5)
        save_fig(fig, name)

    # Размер весов: как L1/L2 «сжимают» модель
    fig, ax = plt.subplots(figsize=(7, 4.8))
    ax.semilogx(lasso["alpha"], lasso["nonzero_coefs"], "o-", color="tab:green")
    ax.set_xlabel("Коэффициент регуляризации α (лог. шкала)")
    ax.set_ylabel("Число ненулевых коэффициентов")
    ax.set_title("Lasso: разреживание модели")
    ax.grid(True, which="major")
    ax.grid(True, which="minor", alpha=0.2, linewidth=0.5)
    save_fig(fig, "fig_lasso_sparsity.png")
    return ridge, lasso, best_ridge, best_lasso, base_tr, base_te


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-show", action="store_true", help="не открывать окна matplotlib")
    args = parser.parse_args()
    RESULTS_DIR.mkdir(exist_ok=True)

    df = step_data()
    X, y = df[FEATURES].to_numpy(), df[TARGET].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split_manual(X, y, TEST_SIZE, RANDOM_SEED)
    print(f"\nОбучающая выборка: {len(X_train)}, тестовая: {len(X_test)}")

    _, lin_tr, lin_te = step_linear(X_train, X_test, y_train, y_test)
    poly, best_degree = step_polynomial(X_train, X_test, y_train, y_test)
    ridge, lasso, b_ridge, b_lasso, base_tr, base_te = step_regularization(
        X_train, X_test, y_train, y_test)

    # Итоговая сводная таблица
    best_poly = poly[poly["degree"] == best_degree].iloc[0]
    summary = pd.DataFrame([
        {"model": "Линейная регрессия", "R2_train": lin_tr["R2"], "R2_test": lin_te["R2"],
         "RMSE_test": lin_te["RMSE"]},
        {"model": f"Полином, степень {best_degree}", "R2_train": best_poly["R2_train"],
         "R2_test": best_poly["R2_test"], "RMSE_test": best_poly["RMSE_test"]},
        {"model": f"Полином, степень {REG_DEGREE} (без регуляризации)", "R2_train": base_tr["R2"],
         "R2_test": base_te["R2"], "RMSE_test": base_te["RMSE"]},
        {"model": f"Ridge, степень {REG_DEGREE}, alpha = {b_ridge['alpha']:.3g}",
         "R2_train": b_ridge["R2_train"], "R2_test": b_ridge["R2_test"],
         "RMSE_test": b_ridge["RMSE_test"]},
        {"model": f"Lasso, степень {REG_DEGREE}, alpha = {b_lasso['alpha']:.3g}",
         "R2_train": b_lasso["R2_train"], "R2_test": b_lasso["R2_test"],
         "RMSE_test": b_lasso["RMSE_test"]},
    ])
    summary.to_csv(RESULTS_DIR / "summary.csv", index=False, float_format="%.6f")
    print("\n=== Сводная таблица ===")
    print(summary.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
