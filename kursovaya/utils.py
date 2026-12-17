"""Метрики и рисунки для курсовой работы (без Keras)."""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 22
CLASSES = [str(i) for i in range(10)]

plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "axes.grid": True, "grid.alpha": 0.3,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10})


def prepare(x):
    """uint8 (N, 28, 28) -> float32 (N, 28, 28, 1) в диапазоне [0, 1]."""
    return (np.asarray(x, dtype="float32") / 255.0)[..., None]


def split_train_val(x, y, val_frac=0.1, seed=SEED):
    idx = np.random.RandomState(seed).permutation(len(x))
    n_val = int(len(x) * val_frac)
    val, tr = idx[:n_val], idx[n_val:]
    return x[tr], y[tr], x[val], y[val]


def confusion_matrix(y_true, y_pred, n=10):
    cm = np.zeros((n, n), dtype=int)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def per_class_metrics(cm):
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(axis=0), 1)
    rec = tp / np.maximum(cm.sum(axis=1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return prec, rec, f1


def accuracy(y, probs):
    return float((np.asarray(probs).argmax(axis=1) == np.asarray(y)).mean())


# ------------------------------------------------------------------ рисунки
def plot_samples(x, y, path, per_class=10):
    fig, axes = plt.subplots(10, per_class, figsize=(per_class * 0.9, 9.2))
    for d in range(10):
        idx = np.where(y == d)[0][:per_class]
        for j in range(per_class):
            ax = axes[d, j]
            ax.axis("off")
            if j < len(idx):
                ax.imshow(x[idx[j]].reshape(28, 28), cmap="gray_r", vmin=0, vmax=1)
    plt.tight_layout(pad=0.2)
    plt.savefig(path)
    plt.close()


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
    fig, ax = plt.subplots(figsize=(6.5, 5.8))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(10), CLASSES)
    ax.set_yticks(range(10), CLASSES)
    ax.grid(False)
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=7,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Предсказанная цифра")
    ax.set_ylabel("Истинная цифра")
    plt.colorbar(im, ax=ax, fraction=0.045, label="доля объектов класса")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_errors(x, y, probs, path, n=20):
    """Самые уверенные ошибки сети."""
    pred = probs.argmax(axis=1)
    wrong = np.where(pred != y)[0]
    order = wrong[np.argsort(-probs[wrong, pred[wrong]])][:n]
    ncols = 10
    nrows = int(np.ceil(max(len(order), 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(1.5 * ncols, 2.0 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for a in axes:
        a.axis("off")
    for a, i in zip(axes, order):
        a.imshow(x[i].reshape(28, 28), cmap="gray_r", vmin=0, vmax=1)
        a.set_title(f"сеть: {pred[i]} ({probs[i, pred[i]]:.2f})\nверно: {y[i]}", fontsize=7, color="red")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_kernels(kernels, path, title="Ядра первого свёрточного слоя"):
    """kernels: (h, w, 1, n)."""
    n = kernels.shape[-1]
    fig, axes = plt.subplots(1, n, figsize=(1.6 * n, 2.0))
    axes = np.atleast_1d(axes)
    vmax = np.abs(kernels).max()
    for i in range(n):
        axes[i].imshow(kernels[:, :, 0, i], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[i].axis("off")
        axes[i].set_title(f"{i + 1}", fontsize=8)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def plot_activations(img, acts, path):
    """img: (28, 28); acts: (h, w, n) – карты признаков первого слоя."""
    n = acts.shape[-1]
    fig, axes = plt.subplots(1, n + 1, figsize=(1.6 * (n + 1), 2.0))
    axes[0].imshow(img, cmap="gray_r")
    axes[0].set_title("вход", fontsize=8)
    for i in range(n):
        axes[i + 1].imshow(acts[:, :, i], cmap="viridis")
        axes[i + 1].set_title(f"карта {i + 1}", fontsize=8)
    for a in axes:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def bar_with_err(labels, means, stds, path, ylabel, title=None, ylim=None, rotate=30, figsize=(8, 4)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.bar(range(len(labels)), means, yerr=stds, capsize=3, color="#4c72b0")
    ax.set_xticks(range(len(labels)), labels, rotation=rotate, ha="right" if rotate else "center")
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    if ylim:
        ax.set_ylim(*ylim)
    for i, v in enumerate(means):
        ax.text(i, v + (0 if ylim is None else 0), f"{v:.4f}", ha="center", va="bottom", fontsize=7)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def augment_dataset(x, y, seed=123, max_shift=2.0, max_rot=10.0, scale_range=(0.9, 1.1)):
    """Исходные изображения + одна случайно искажённая копия каждого."""
    import simulate as S
    xa = S.perturb_batch(x, seed, max_shift=max_shift, max_rot=max_rot, scale_range=scale_range)
    return np.concatenate([x, xa]), np.concatenate([y, y])
