"""Общие функции для train.py и check.py (ЛР 6): подготовка данных, метрики, рисунки, чтение изображений.

Модуль не импортирует Keras, поэтому его можно проверять отдельно.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 22
CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
IMG_SIZE = 28

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


# ------------------------------------------------------------------ данные
def prepare(x):
    """uint8 (N, 28, 28) -> float32 (N, 28, 28, 1) в диапазоне [0, 1]."""
    return (np.asarray(x, dtype="float32") / 255.0)[..., None]


def split_train_val(x, y, val_frac=0.1, seed=SEED):
    """Случайное разбиение обучающей выборки на обучающую и валидационную части."""
    idx = np.random.RandomState(seed).permutation(len(x))
    n_val = int(len(x) * val_frac)
    val, tr = idx[:n_val], idx[n_val:]
    return x[tr], y[tr], x[val], y[val]


# ------------------------------------------------------------------ метрики
def confusion_matrix(y_true, y_pred, n_classes=10):
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def per_class_metrics(cm):
    """Точность (precision), полнота (recall) и F1 для каждого класса по матрице ошибок."""
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(axis=0), 1)
    rec = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return prec, rec, f1


# ------------------------------------------------------------------ рисунки
def plot_history(hist, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    ep = np.arange(1, len(hist["loss"]) + 1)
    for ax, key, ttl in zip(axes, ["loss", "accuracy"], ["Функция потерь", "Точность"]):
        ax.plot(ep, hist[key], "o-", ms=3, label="обучающая")
        ax.plot(ep, hist["val_" + key], "o-", ms=3, label="валидационная")
        ax.set_xlabel("Эпоха")
        ax.set_ylabel(ttl)
        ax.legend()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_confusion(cm, path):
    cmn = cm / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10), CLASS_NAMES, rotation=60, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.grid(False)
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Предсказанный класс")
    ax.set_ylabel("Истинный класс")
    plt.colorbar(im, ax=ax, fraction=0.04, label="доля объектов класса")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_examples(x, y_true, y_pred, path, n=20, title=None, seed=SEED):
    idx = np.random.RandomState(seed).choice(len(x), n, replace=False)
    show_grid(x, y_true, y_pred, idx, path, title)


def show_grid(x, y_true, y_pred, idx, path, title=None, ncols=10, probs=None):
    nrows = int(np.ceil(len(idx) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.6 * ncols, 2.4 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for a in axes:
        a.axis("off")
    for a, i in zip(axes, idx):
        a.imshow(x[i, :, :, 0], cmap="gray", vmin=0, vmax=1)
        ok = y_true[i] == y_pred[i]
        txt = f"{CLASS_NAMES[y_pred[i]]}" + ("" if ok else f"\n(верно: {CLASS_NAMES[y_true[i]]})")
        if probs is not None:
            txt += f"\n{probs[i, y_pred[i]]:.2f}"
        a.set_title(txt, fontsize=6.5, color="green" if ok else "red")
    if title:
        fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_errors(x, y_true, probs, path, n=20):
    """Ошибки, в которых сеть была наиболее уверена."""
    pred = probs.argmax(axis=1)
    wrong = np.where(pred != y_true)[0]
    order = wrong[np.argsort(-probs[wrong, pred[wrong]])][:n]
    show_grid(x, y_true, pred, order, path, "Самые уверенные ошибки сети", probs=probs)


def plot_filters(kernels, path):
    """Ядра первого свёрточного слоя (kernels: (h, w, 1, n))."""
    n = kernels.shape[-1]
    ncols = 8
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.3 * ncols, 1.3 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for a in axes:
        a.axis("off")
    for i in range(n):
        axes[i].imshow(kernels[:, :, 0, i], cmap="RdBu_r", vmin=-np.abs(kernels).max(), vmax=np.abs(kernels).max())
    fig.suptitle("Ядра первого свёрточного слоя")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


# ------------------------------------------------------------------ чтение изображений
def load_image(path, invert=None):
    """Читает файл изображения и приводит его к виду, принятому в Fashion-MNIST.

    В Fashion-MNIST предмет светлый на тёмном фоне, размер 28x28, оттенки серого.
    Фотографии обычно устроены наоборот, поэтому по умолчанию (invert=None) инверсия
    включается автоматически, если средняя яркость краёв кадра выше 127.
    Изображение вписывается в квадрат без искажения пропорций.
    """
    from PIL import Image
    im = Image.open(path).convert("L")
    a = np.asarray(im, dtype="float32")
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]).mean()
    if invert is None:
        invert = border > 127
    if invert:
        a = 255 - a
        border = 255 - border
    side = max(a.shape)
    canvas = np.full((side, side), border, dtype="float32")
    oy, ox = (side - a.shape[0]) // 2, (side - a.shape[1]) // 2
    canvas[oy:oy + a.shape[0], ox:ox + a.shape[1]] = a
    small = Image.fromarray(canvas.astype("uint8")).resize((IMG_SIZE, IMG_SIZE), Image.LANCZOS)
    return (np.asarray(small, dtype="float32") / 255.0)[..., None]


def class_index(name):
    """Номер класса по названию папки: имя класса (без учёта регистра) или цифра 0-9."""
    name = name.strip()
    if name.isdigit() and 0 <= int(name) <= 9:
        return int(name)
    low = [c.lower().replace("/", "_").replace(" ", "_") for c in CLASS_NAMES]
    key = name.lower().replace("/", "_").replace(" ", "_")
    return low.index(key) if key in low else None


def folder_dataset(root, invert=None):
    """Папка с подпапками по классам -> (x, y, список файлов). Лишние подпапки пропускаются."""
    xs, ys, files = [], [], []
    for sub in sorted(Path(root).iterdir()):
        if not sub.is_dir():
            continue
        k = class_index(sub.name)
        if k is None:
            print(f"Пропущена папка {sub.name}: не соответствует классу")
            continue
        for f in sorted(sub.iterdir()):
            if f.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                xs.append(load_image(f, invert))
                ys.append(k)
                files.append(str(f))
    if not xs:
        raise SystemExit("В папке не найдено изображений в подпапках с названиями классов")
    return np.stack(xs), np.array(ys), files
