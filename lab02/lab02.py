"""Лабораторная работа №2. Pandas и основы Python.

Вариант 2: y = cos(x1 + x2).

Шаги работы:
1. Генерация CSV-файла (x1, x2, y) с помощью pandas и numpy.linspace.
2. Чтение файла и построение графиков y(x1) при x2 = const и y(x2) при x1 = const.
3. Вывод среднего, минимума и максимума по каждому столбцу.
4. Сохранение строк, где x1 < mean(x1) ИЛИ x2 < mean(x2), в новый CSV-файл.
5. Построение 3D-графика y(x1, x2) в отдельном окне (mplot3d).

"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (регистрация 3D-проекции)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data.csv"
FILTERED_FILE = BASE_DIR / "data_filtered.csv"
STATS_FILE = BASE_DIR / "stats.csv"

N_POINTS = 30                 # точек по каждой оси -> 30 * 30 = 900 строк (> 400)
X_MIN, X_MAX = -np.pi, np.pi  # диапазон изменения x1 и x2
X1_CONST = 1.0                # значение x1 для графика y(x2)
X2_CONST = 1.0                # значение x2 для графика y(x1)


def func(x1, x2):
    """Функция варианта 2."""
    return np.cos(x1 + x2)

"""Шаг 1. Генерирует сетку значений x1, x2 и записывает CSV."""
def generate_csv(path):
    x1_values = np.linspace(X_MIN, X_MAX, N_POINTS)
    x2_values = np.linspace(X_MIN, X_MAX, N_POINTS)
    # Полная сетка нужна, чтобы можно было фиксировать одну переменную
    # и строить график по другой, а также строить поверхность.
    x1_grid, x2_grid = np.meshgrid(x1_values, x2_values)
    df = pd.DataFrame({
        "x1": x1_grid.ravel(),
        "x2": x2_grid.ravel(),
        "y": func(x1_grid, x2_grid).ravel(),
    })
    df.to_csv(path, index=False)
    print(f"Файл {path.name} создан: {len(df)} строк, столбцы {list(df.columns)}")

"""Возвращает значение из столбца, ближайшее к target (для фиксации x = const)."""
def nearest_value(series, target):
    unique = series.unique()
    return unique[np.argmin(np.abs(unique - target))]

"""Шаг 2. Графики y(x1) при x2 = const и y(x2) при x1 = const."""

def plot_slices(df, out_path):
    
    x2_const = nearest_value(df["x2"], X2_CONST)
    x1_const = nearest_value(df["x1"], X1_CONST)

    slice_x1 = df[df["x2"] == x2_const].sort_values("x1")
    slice_x2 = df[df["x1"] == x1_const].sort_values("x2")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(slice_x1["x1"], slice_x1["y"], "-", color="tab:blue", alpha=0.5)
    axes[0].plot(slice_x1["x1"], slice_x1["y"], "o", color="tab:blue")
    axes[0].set_title(f"y(x1) при x2 = {x2_const:.3f}")
    axes[0].set_xlabel("x1")
    axes[0].set_ylabel("y")
    axes[0].grid(True)

    axes[1].plot(slice_x2["x2"], slice_x2["y"], "-", color="tab:red", alpha=0.5)
    axes[1].plot(slice_x2["x2"], slice_x2["y"], "o", color="tab:red")
    axes[1].set_title(f"y(x2) при x1 = {x1_const:.3f}")
    axes[1].set_xlabel("x2")
    axes[1].set_ylabel("y")
    axes[1].grid(True)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Графики сечений сохранены: {out_path.name}")
    return fig


"""Шаг 3. Среднее, минимум и максимум для каждого столбца."""

def print_statistics(df):
    
    stats = df[["x1", "x2", "y"]].agg(["mean", "min", "max"])
    print("\nСтатистика по столбцам:")
    print(stats.to_string(float_format=lambda v: f"{v:.6f}"))
    stats.to_csv(STATS_FILE, float_format="%.6f")
    return stats

"""Шаг 4. Строки, где x1 < mean(x1) ИЛИ x2 < mean(x2)."""
def save_filtered(df, stats, path):
    
    mean_x1 = stats.loc["mean", "x1"]
    mean_x2 = stats.loc["mean", "x2"]
    mask = (df["x1"] < mean_x1) | (df["x2"] < mean_x2)
    filtered = df[mask]
    filtered.to_csv(path, index=False)
    print(f"\nУсловие: x1 < {mean_x1:.6f} или x2 < {mean_x2:.6f}")
    print(f"Отобрано строк: {len(filtered)} из {len(df)} -> {path.name}")


"""Шаг 5. 3D-график y(x1, x2) в отдельном окне (отдельная фигура)."""

def plot_3d(df, out_path):
    pivot = df.pivot(index="x2", columns="x1", values="y")
    x1_grid, x2_grid = np.meshgrid(pivot.columns.values, pivot.index.values)

    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    surf = ax.plot_surface(x1_grid, x2_grid, pivot.values, cmap="viridis",
                           edgecolor="none", alpha=0.95)
    ax.set_title("y = cos(x1 + x2)")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.set_zlabel("y")
    fig.colorbar(surf, shrink=0.6, aspect=12, pad=0.1)
    fig.savefig(out_path, dpi=150)
    print(f"3D-график сохранён: {out_path.name}")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-show", action="store_true",
                        help="не открывать окна matplotlib, только сохранить рисунки")
    args = parser.parse_args()

    generate_csv(DATA_FILE)                       # 1
    df = pd.read_csv(DATA_FILE)                   # 2: открываем файл через pandas
    print("\nПервые строки файла:")
    print(df.head().to_string(index=False))

    plot_slices(df, BASE_DIR / "fig_slices.png")  # 2
    stats = print_statistics(df)                  # 3
    save_filtered(df, stats, FILTERED_FILE)       # 4
    plot_3d(df, BASE_DIR / "fig_3d.png")          # 5

    if not args.no_show:
        plt.show()  # каждая фигура открывается в своём окне


if __name__ == "__main__":
    main()
