"""Курсовая работа: система распознавания рукописных цифр (упрощённый аналог LeNet-5, MNIST).

Эксперименты выполняются стадиями; результаты каждой стадии сохраняются в results/*.csv, поэтому
после обрыва (например, в Google Colab) запуск можно повторить – завершённые прогоны пропускаются.

  data      описание набора, разбиение, примеры
  ablation  сравнение архитектур: MLP, LeNet-5, упрощённые варианты (активация, подвыборка, Dropout)
  hyper     подбор гиперпараметров (оптимизатор, шаг обучения, размер пакета)
  final     обучение итоговой модели, оценка, сохранение в model/
  aug       влияние аугментации на устойчивость к искажениям
  system    проверка системы целиком: предобработка + сеть на изображениях «с холста»

Запуск:
  python experiments.py                  все стадии (с GPU ≈ 30–40 мин)
  python experiments.py --quick          проверка работоспособности (несколько минут)
  python experiments.py --stages data ablation --seeds 3
  python experiments.py --force          пересчитать всё заново
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import pandas as pd

import preprocess as P
import simulate as S
import utils as U

BASE = Path(__file__).resolve().parent
RES = BASE / "results"
MODEL_DIR = BASE / "model"

STAGES = ["data", "ablation", "hyper", "final", "aug", "system"]

ABLATION = [
    ("mlp", dict(arch="mlp")),
    ("lenet5", dict(arch="lenet5")),
    ("lenet_s_tanh_avg", dict(arch="lenet_s", act="tanh", pool="avg")),
    ("lenet_s_relu_avg", dict(arch="lenet_s", act="relu", pool="avg")),
    ("lenet_s_tanh_max", dict(arch="lenet_s", act="tanh", pool="max")),
    ("lenet_s_relu_max", dict(arch="lenet_s", act="relu", pool="max")),
    ("lenet_s_relu_max_do", dict(arch="lenet_s", act="relu", pool="max", dropout=0.3)),
]
HYPER = [
    ("adam_lr1e-3_bs128 (база)", dict(opt="adam", lr=1e-3, batch=128)),
    ("adam_lr1e-2_bs128", dict(opt="adam", lr=1e-2, batch=128)),
    ("adam_lr3e-4_bs128", dict(opt="adam", lr=3e-4, batch=128)),
    ("adam_lr1e-3_bs32", dict(opt="adam", lr=1e-3, batch=32)),
    ("adam_lr1e-3_bs256", dict(opt="adam", lr=1e-3, batch=256)),
    ("adam_lr1e-3_bs512", dict(opt="adam", lr=1e-3, batch=512)),
    ("sgd_m0.9_lr1e-2_bs128", dict(opt="sgd", lr=1e-2, batch=128)),
    ("sgd_m0.9_lr5e-2_bs128", dict(opt="sgd", lr=5e-2, batch=128)),
    ("rmsprop_lr1e-3_bs128", dict(opt="rmsprop", lr=1e-3, batch=128)),
]
# условия для проверки устойчивости: параметры S.perturb_batch
CONDITIONS = {
    "без искажений": dict(),
    "сдвиг до 4 пикс.": dict(max_shift=4),
    "поворот до 15°": dict(max_rot=15),
    "масштаб 0,7–1,3": dict(scale_range=(0.7, 1.3)),
    "шум σ = 0,25": dict(noise=0.25),
    "все вместе": dict(max_shift=3, max_rot=10, scale_range=(0.8, 1.2), noise=0.1),
}


# ===================================================================== Keras-реализация
class KerasBackend:
    """Все обращения к Keras собраны здесь (чтобы остальную логику можно было проверять без Keras)."""

    def __init__(self):
        import keras
        self.keras = keras
        import models
        self.models = models

    def info(self):
        return {"keras": self.keras.__version__, "backend": self.keras.backend.backend()}

    def load_mnist(self):
        (xtr, ytr), (xte, yte) = self.keras.datasets.mnist.load_data()
        return xtr, ytr, xte, yte

    def build(self, spec):
        return self.models.build_model(spec)

    def set_seed(self, seed):
        self.keras.utils.set_random_seed(seed)

    def fit(self, model, data, epochs, batch, patience=3, verbose=0):
        x_tr, y_tr, x_val, y_val = data
        cb = [self.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                                 restore_best_weights=True)]
        h = model.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=epochs, batch_size=batch,
                      callbacks=cb, verbose=verbose)
        return h.history

    def predict(self, model, x):
        return model.predict(x, batch_size=512, verbose=0)

    def predict_one(self, model, x):
        return model.predict(x[None], verbose=0)[0]

    def count_params(self, model):
        return int(model.count_params())

    def save(self, model, path):
        model.save(path)

    def load(self, path):
        return self.keras.models.load_model(path)

    def first_conv_kernels(self, model):
        for layer in model.layers:
            if isinstance(layer, self.keras.layers.Conv2D):
                return layer.get_weights()[0]
        return None

    def first_conv_activations(self, model, x):
        for layer in model.layers:
            if isinstance(layer, self.keras.layers.Conv2D):
                sub = self.keras.Model(model.inputs, layer.output)
                return sub.predict(x, verbose=0)
        return None

    def summary_lines(self, model):
        lines = []
        model.summary(print_fn=lambda s, **kw: lines.append(s))
        return lines

    def layer_rows(self, model):
        rows = []
        for layer in model.layers:
            try:
                shape = str(tuple(layer.output.shape[1:]))
            except Exception:
                shape = ""
            rows.append({"слой": layer.name, "тип": type(layer).__name__, "выход": shape,
                         "параметров": int(layer.count_params())})
        return rows


# ===================================================================== общие функции
def log(*a):
    print(*a, flush=True)


def load_data(be, args):
    xtr, ytr, xte, yte = be.load_mnist()
    if args.subset:
        xtr, ytr = xtr[:args.subset], ytr[:args.subset]
        xte, yte = xte[:max(1000, args.subset // 6)], yte[:max(1000, args.subset // 6)]
    x_all, x_te = U.prepare(xtr), U.prepare(xte)
    x_tr, y_tr, x_val, y_val = U.split_train_val(x_all, ytr)
    return dict(x_tr=x_tr, y_tr=y_tr, x_val=x_val, y_val=y_val, x_te=x_te, y_te=yte,
                x_all=x_all, y_all=ytr)


def timed_predict(be, model, x):
    t0 = time.time()
    p = be.predict(model, x)
    return p, time.time() - t0


def run_one(be, spec, D, epochs, seed, patience=3, train=None, verbose=0):
    """Обучает одну модель; возвращает (словарь результатов, модель, история)."""
    be.set_seed(seed)
    model = be.build(spec)
    x_tr, y_tr = (D["x_tr"], D["y_tr"]) if train is None else train
    t0 = time.time()
    hist = be.fit(model, (x_tr, y_tr, D["x_val"], D["y_val"]), epochs, spec.get("batch", 128),
                  patience=patience, verbose=verbose)
    secs = time.time() - t0
    p_val = be.predict(model, D["x_val"])
    p_te, t_inf = timed_predict(be, model, D["x_te"])
    best = int(np.argmin(hist["val_loss"])) + 1
    eps = np.clip(p_te[np.arange(len(D["y_te"])), D["y_te"]], 1e-12, 1)
    row = {"seed": seed, "params": be.count_params(model), "epochs": len(hist["loss"]),
           "best_epoch": best, "train_s": secs, "s_per_epoch": secs / len(hist["loss"]),
           "val_acc": U.accuracy(D["y_val"], p_val), "test_acc": U.accuracy(D["y_te"], p_te),
           "test_loss": float(-np.log(eps).mean()),
           "infer_ms_per_1000": 1000 * t_inf / len(D["x_te"]) * 1000}
    return row, model, hist


def run_grid(csv_path, jobs, force, fn):
    """jobs: список (ключ-словарь, функция запуска). Уже посчитанные ключи пропускаются."""
    done = pd.DataFrame() if (force or not csv_path.exists()) else pd.read_csv(csv_path)
    rows = done.to_dict("records")
    keys = {tuple(str(r[k]) for k in fn) for r in rows}
    for key, job in jobs:
        kt = tuple(str(key[k]) for k in fn)
        if kt in keys:
            continue
        res = job()
        rows.append({**key, **res})
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        log("  ", key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()
                        if k in ("val_acc", "test_acc", "epochs", "train_s")})
    return pd.DataFrame(rows)


def mean_std(df, by, cols):
    g = df.groupby(by, sort=False)[cols].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()


# ===================================================================== стадии
def stage_data(be, D, args):
    log("== data")
    cnt = pd.DataFrame({"цифра": range(10),
                        "обучающая (всего)": np.bincount(D["y_all"], minlength=10),
                        "обучающая (после выделения валидации)": np.bincount(D["y_tr"], minlength=10),
                        "валидационная": np.bincount(D["y_val"], minlength=10),
                        "тестовая": np.bincount(D["y_te"], minlength=10)})
    cnt.to_csv(RES / "class_counts.csv", index=False)
    x = D["x_all"]
    stats = {"n_train": len(D["x_tr"]), "n_val": len(D["x_val"]), "n_test": len(D["x_te"]),
             "pixel_mean": float(x.mean()), "pixel_std": float(x.std()),
             "nonzero_fraction": float((x > 0).mean()), "mean_ink_fraction_gt_half": float((x > 0.5).mean()),
             "com_y_mean": float(np.mean([P.center_of_mass(im[..., 0])[0] for im in x[:2000]])),
             "com_x_mean": float(np.mean([P.center_of_mass(im[..., 0])[1] for im in x[:2000]]))}
    (RES / "data_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    U.plot_samples(D["x_tr"], D["y_tr"], RES / "fig_samples.png")
    log(stats)


def stage_ablation(be, D, args):
    log("== ablation")
    csv = RES / "ablation_runs.csv"
    jobs = []
    for name, spec in ABLATION:
        for s in range(args.seeds):
            jobs.append(({"model": name, "seed": 100 + s},
                         lambda spec=spec, s=s: run_one(be, spec, D, args.epochs, 100 + s)[0] | {}))
    df = run_grid(csv, jobs, args.force, ["model", "seed"])
    df = df.drop(columns=[c for c in df.columns if c.endswith(".1")], errors="ignore")
    summ = mean_std(df, "model", ["params", "epochs", "s_per_epoch", "infer_ms_per_1000", "val_acc", "test_acc"])
    summ.to_csv(RES / "ablation.csv", index=False)
    U.bar_with_err(list(summ["model"]), list(summ["test_acc_mean"]), list(summ["test_acc_std"].fillna(0)),
                   RES / "fig_ablation.png", "Точность на тестовой выборке",
                   ylim=(max(0.0, summ["test_acc_mean"].min() - 0.01), 1.0), figsize=(9, 4.2))
    log(summ[["model", "params_mean", "val_acc_mean", "test_acc_mean", "test_acc_std"]].round(4).to_string())


def pick_arch():
    df = pd.read_csv(RES / "ablation_runs.csv")
    df = df[df["model"].str.startswith("lenet_s")]
    best = df.groupby("model", sort=False)["val_acc"].mean().idxmax()
    spec = dict(dict(ABLATION)[best])
    spec["name"] = best
    return best, spec


def stage_hyper(be, D, args):
    log("== hyper")
    arch_name, arch = pick_arch()
    log("архитектура (по валидационной точности):", arch_name)
    jobs = []
    for name, hp in HYPER:
        for s in range(args.hyper_seeds):
            spec = {**arch, **hp}
            jobs.append(({"config": name, "seed": 200 + s},
                         lambda spec=spec, s=s: run_one(be, spec, D, args.epochs, 200 + s)[0]))
    df = run_grid(RES / "hyper_runs.csv", jobs, args.force, ["config", "seed"])
    summ = mean_std(df, "config", ["epochs", "s_per_epoch", "val_acc", "test_acc"])
    summ.to_csv(RES / "hyper.csv", index=False)
    U.bar_with_err(list(summ["config"]), list(summ["val_acc_mean"]), list(summ["val_acc_std"].fillna(0)),
                   RES / "fig_hyper.png", "Точность на валидационной выборке",
                   ylim=(max(0.0, summ["val_acc_mean"].min() - 0.005), 1.0), rotate=45, figsize=(9, 4.6))
    log(summ[["config", "val_acc_mean", "test_acc_mean"]].round(4).to_string())


def pick_hyper():
    df = pd.read_csv(RES / "hyper_runs.csv")
    best = df.groupby("config", sort=False)["val_acc"].mean().idxmax()
    return best, dict(dict(HYPER)[best])


def final_spec():
    arch_name, arch = pick_arch()
    hp_name, hp = pick_hyper()
    return {**arch, **hp}, arch_name, hp_name


def stage_final(be, D, args):
    log("== final")
    spec, arch_name, hp_name = final_spec()
    log("итоговая конфигурация:", spec)
    row, model, hist = run_one(be, spec, D, args.final_epochs, U.SEED, patience=4, verbose=2)
    pd.DataFrame(hist).to_csv(RES / "history.csv", index_label="epoch")
    U.plot_history(hist, RES / "fig_history.png")
    probs = be.predict(model, D["x_te"])
    pred = probs.argmax(axis=1)
    cm = U.confusion_matrix(D["y_te"], pred)
    prec, rec, f1 = U.per_class_metrics(cm)
    pd.DataFrame(cm).to_csv(RES / "confusion_matrix.csv")
    pd.DataFrame({"цифра": range(10), "объектов": cm.sum(axis=1), "precision": prec, "recall": rec,
                  "F1": f1}).to_csv(RES / "per_class.csv", index=False)
    U.plot_confusion(cm, RES / "fig_confusion.png")
    U.plot_errors(D["x_te"], D["y_te"], probs, RES / "fig_errors.png")
    k = be.first_conv_kernels(model)
    if k is not None:
        U.plot_kernels(k, RES / "fig_kernels.png")
    try:
        i = int(np.where(D["y_te"] == 7)[0][0])
        acts = be.first_conv_activations(model, D["x_te"][i:i + 1])
        if acts is not None:
            U.plot_activations(D["x_te"][i, :, :, 0], acts[0], RES / "fig_activations.png")
    except Exception as e:                       # рисунок вспомогательный
        log("активации не построены:", e)
    be.save(model, MODEL_DIR / "mnist_lenet_s.keras")
    (RES / "model_summary.txt").write_text("\n".join(be.summary_lines(model)), encoding="utf-8")
    pd.DataFrame(be.layer_rows(model)).to_csv(RES / "layers.csv", index=False)
    errs = np.where(pred != D["y_te"])[0]
    pairs = pd.Series([f"{D['y_te'][i]}->{pred[i]}" for i in errs]).value_counts().head(10)
    pairs.rename("число").to_csv(RES / "top_confusions.csv", index_label="пара")
    info = {**row, "arch": arch_name, "hyper": hp_name, "spec": spec, "n_errors": int(len(errs)),
            "macro_f1": float(f1.mean()), **be.info(), "seed": U.SEED,
            "model_size_kb": (MODEL_DIR / "mnist_lenet_s.keras").stat().st_size / 1024}
    (RES / "metrics.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"тестовая точность {row['test_acc']:.4f}, ошибок {len(errs)}")


def perturbed_tests(D):
    out = {}
    for i, (name, kw) in enumerate(CONDITIONS.items()):
        out[name] = D["x_te"] if not kw else S.perturb_batch(D["x_te"], 777 + i, **kw)
    return out


def stage_aug(be, D, args):
    log("== aug")
    spec, _, _ = final_spec()
    spec_ref = dict(arch="lenet5")
    xa, ya = U.augment_dataset(D["x_tr"], D["y_tr"])
    tests = perturbed_tests(D)
    rows = []
    csv = RES / "aug_runs.csv"
    done = pd.read_csv(csv) if (csv.exists() and not args.force) else pd.DataFrame()
    rows = done.to_dict("records")
    have = {(r["model"], r["aug"], r["seed"]) for r in rows}
    for mname, sp in [("lenet_s", spec), ("lenet5", spec_ref)]:
        for aug in (False, True):
            for s in range(args.aug_seeds):
                seed = 300 + s
                if (mname, aug, seed) in have:
                    continue
                train = (xa, ya) if aug else None
                row, model, _ = run_one(be, sp, D, args.epochs, seed, train=train)
                for cname, xt in tests.items():
                    p = be.predict(model, xt)
                    row[cname] = U.accuracy(D["y_te"], p)
                rows.append({"model": mname, "aug": aug, **row})
                pd.DataFrame(rows).to_csv(csv, index=False)
                log("  ", mname, aug, seed, round(row["без искажений"], 4), round(row["все вместе"], 4))
                if mname == "lenet_s" and aug and s == 0:
                    be.save(model, MODEL_DIR / "mnist_lenet_s_aug.keras")
    df = pd.DataFrame(rows)
    cols = list(CONDITIONS)
    summ = df.groupby(["model", "aug"], sort=False)[cols].agg(["mean", "std"])
    summ.columns = [f"{a}|{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(RES / "aug.csv", index=False)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.2))
    labels = [f"{m}{' + аугм.' if a else ''}" for (m, a) in summ.index]
    w = 0.8 / len(labels)
    for i, lab in enumerate(labels):
        means = [summ.iloc[i][f"{c}|mean"] for c in cols]
        ax.bar(np.arange(len(cols)) + (i - (len(labels) - 1) / 2) * w, means, w, label=lab)
    ax.set_xticks(range(len(cols)), cols, rotation=15)
    ax.set_ylabel("Точность на тестовой выборке")
    ax.set_ylim(max(0.0, float(summ[[f"{c}|mean" for c in cols]].min().min()) - 0.03), 1.0)
    ax.legend(fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(RES / "fig_aug.png")
    plt.close()
    log(summ.round(4).to_string())


def export_pngs(D, directory, n=200):
    from PIL import Image
    directory.mkdir(parents=True, exist_ok=True)
    files = []
    for i in range(n):
        f = directory / f"{i:04d}_label{D['y_te'][i]}.png"
        Image.fromarray((D["x_te"][i, :, :, 0] * 255).astype("uint8")).save(f)
        files.append(f)
    return files


def stage_system(be, D, args):
    log("== system")
    import tempfile
    from PIL import Image
    n = min(args.system_n, len(D["x_te"]))
    x28, y = D["x_te"][:n, :, :, 0], D["y_te"][:n]
    models = {}
    for key, fn in [("без аугментации", "mnist_lenet_s.keras"), ("с аугментацией", "mnist_lenet_s_aug.keras")]:
        if (MODEL_DIR / fn).exists():
            models[key] = be.load(MODEL_DIR / fn)
    conds = {"белое на чёрном": dict(invert=False), "чёрное на белом": dict(invert=True),
             "чёрное на белом, шум и градиент": dict(invert=True, noise=0.05, gradient=0.3)}
    rows, examples = [], {}
    for ci, (cname, kw) in enumerate(conds.items()):
        rng = np.random.RandomState(2024 + ci)
        canv = [S.draw_on_canvas(im, rng, **kw) for im in x28]
        for meth, fn in [("простое масштабирование", P.naive_resize), ("предобработка to_mnist", P.to_mnist)]:
            xs, ok = [], []
            for c in canv:
                try:
                    xs.append(fn(c)); ok.append(True)
                except ValueError:
                    xs.append(np.zeros((28, 28), dtype="float32")); ok.append(False)
            xs = np.stack(xs)[..., None]
            if cname == "чёрное на белом, шум и градиент":
                examples[meth] = xs[:8, :, :, 0]
            for mname, model in models.items():
                p = be.predict(model, xs)
                rows.append({"условия": cname, "обработка": meth, "модель": mname,
                             "точность": U.accuracy(y, p), "отказов": int(len(ok) - sum(ok)), "n": n})
                log("  ", cname, meth, mname, round(rows[-1]["точность"], 4))
        if cname == "чёрное на белом, шум и градиент":
            examples["canvas"] = canv[:8]
    pd.DataFrame(rows).to_csv(RES / "system.csv", index=False)
    # рисунок: холст – простое масштабирование – предобработка
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 8, figsize=(12, 4.8))
    for j in range(8):
        axes[0, j].imshow(examples["canvas"][j], cmap="gray", vmin=0, vmax=255)
        axes[1, j].imshow(examples["простое масштабирование"][j], cmap="gray_r", vmin=0, vmax=1)
        axes[2, j].imshow(examples["предобработка to_mnist"][j], cmap="gray_r", vmin=0, vmax=1)
        for i in range(3):
            axes[i, j].axis("off")
    for i, t in enumerate(["холст 200×200", "простое масштабирование", "предобработка to_mnist"]):
        axes[i, 0].set_title(t, fontsize=8, loc="left")
    plt.tight_layout()
    plt.savefig(RES / "fig_system_examples.png")
    plt.close()
    # файловый тест и задержка
    mk = "без аугментации" if "без аугментации" in models else next(iter(models))
    model = models[mk]
    with tempfile.TemporaryDirectory() as td:
        files = export_pngs(D, Path(td), 200)
        pred_files, t_one = [], []
        for f in files:
            im = Image.open(f)
            t0 = time.time()
            xin = P.to_mnist(im)[..., None]
            pr = be.predict_one(model, xin)
            t_one.append(time.time() - t0)
            pred_files.append(int(pr.argmax()))
    arr_pred = be.predict(model, D["x_te"][:200]).argmax(axis=1)
    fres = {"model": mk, "n_files": 200,
            "accuracy_files": float((np.array(pred_files) == D["y_te"][:200]).mean()),
            "agreement_with_array": float((np.array(pred_files) == arr_pred).mean()),
            "latency_ms_mean": 1000 * float(np.mean(t_one[10:])),
            "latency_ms_median": 1000 * float(np.median(t_one[10:]))}
    (RES / "system_files.json").write_text(json.dumps(fres, ensure_ascii=False, indent=2), encoding="utf-8")
    log(fres)


# ===================================================================== main
def main(be=None, argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", nargs="+", default=STAGES, choices=STAGES)
    ap.add_argument("--seeds", type=int, default=5, help="запусков на архитектуру (стадия ablation)")
    ap.add_argument("--hyper-seeds", type=int, default=2)
    ap.add_argument("--aug-seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=12, help="максимум эпох в экспериментах")
    ap.add_argument("--final-epochs", type=int, default=25)
    ap.add_argument("--system-n", type=int, default=5000, help="сколько тестовых изображений для стадии system")
    ap.add_argument("--subset", type=int, default=0, help="использовать только первые N обучающих изображений (отладка)")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    if args.quick:
        args.seeds, args.hyper_seeds, args.aug_seeds = 2, 1, 1
        args.epochs, args.final_epochs, args.system_n = 2, 3, 1000
    RES.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)
    be = be or KerasBackend()
    D = load_data(be, args)
    log(f"обучающая {len(D['x_tr'])}, валидационная {len(D['x_val'])}, тестовая {len(D['x_te'])}")
    fns = {"data": stage_data, "ablation": stage_ablation, "hyper": stage_hyper, "final": stage_final,
           "aug": stage_aug, "system": stage_system}
    for st in STAGES:
        if st in args.stages:
            t0 = time.time()
            fns[st](be, D, args)
            log(f"стадия {st}: {time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
