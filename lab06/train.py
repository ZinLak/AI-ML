"""Лабораторная работа №6. Свёрточные нейронные сети (Keras).

Задача: классификация изображений одежды Fashion-MNIST (60 000 обучающих и 10 000 тестовых
изображений 28x28 в оттенках серого, 10 классов).

Шаги:
1. Загрузка обучающей выборки, нормировка в [0, 1], выделение валидационной части (10 %).
2. Создание свёрточной сети (два блока Conv-Conv-MaxPool-Dropout и полносвязная часть).
3. Обучение с ранней остановкой по валидационной функции потерь.
4. Оценка на тестовой выборке, сохранение модели в файл model/fashion_cnn.keras.
5. Сравнение архитектур (MLP без свёрток, малая CNN, основная CNN, CNN без Dropout)
   по нескольким запускам с разными начальными значениями генератора.

Запуск:  python train.py                  полный эксперимент (с GPU ≈ 10–20 мин)
         python train.py --no-compare     только основная модель (≈ 2–5 мин с GPU)
         python train.py --quick          проверка работоспособности (2 эпохи)
Результаты (таблицы, рисунки) сохраняются в results/, модель — в model/.
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import keras
import numpy as np
import pandas as pd
from keras import layers

import common as C

BASE = Path(__file__).resolve().parent
RES = BASE / "results"
MODEL_DIR = BASE / "model"
BATCH = 128


# ------------------------------------------------------------------ модели
def conv_block(x, filters, dropout):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.Conv2D(filters, 3, activation="relu")(x)
    x = layers.MaxPooling2D(2)(x)
    if dropout:
        x = layers.Dropout(0.25)(x)
    return x


def build_model(kind="cnn"):
    inp = keras.Input(shape=(28, 28, 1))
    if kind == "mlp":                                   # без свёрточных слоёв (для сравнения)
        x = layers.Flatten()(inp)
        x = layers.Dense(256, activation="relu")(x)
        x = layers.Dense(128, activation="relu")(x)
    elif kind == "cnn_small":                           # один свёрточный слой
        x = layers.Conv2D(32, 3, activation="relu")(inp)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Flatten()(x)
        x = layers.Dense(128, activation="relu")(x)
    else:                                               # cnn (основная) и cnn_nodrop
        drop = kind == "cnn"
        x = conv_block(inp, 32, drop)
        x = conv_block(x, 64, drop)
        x = layers.Flatten()(x)
        x = layers.Dense(128, activation="relu")(x)
        if drop:
            x = layers.Dropout(0.5)(x)
    out = layers.Dense(10, activation="softmax")(x)
    model = keras.Model(inp, out, name=kind)
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def fit(model, data, epochs, patience=3, verbose=2):
    x_tr, y_tr, x_val, y_val = data
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)]
    t0 = time.time()
    h = model.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=epochs, batch_size=BATCH,
                  callbacks=cb, verbose=verbose)
    return h.history, time.time() - t0


# ------------------------------------------------------------------ основной запуск
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20, help="максимум эпох основной модели")
    ap.add_argument("--compare-epochs", type=int, default=12, help="максимум эпох в сравнении архитектур")
    ap.add_argument("--seeds", type=int, default=3, help="число запусков для каждой архитектуры в сравнении")
    ap.add_argument("--no-compare", action="store_true")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.epochs, args.compare_epochs, args.seeds = 2, 2, 2
    RES.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    # ---- данные
    (x_all, y_all), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    x_all, x_test = C.prepare(x_all), C.prepare(x_test)
    x_tr, y_tr, x_val, y_val = C.split_train_val(x_all, y_all)
    data = (x_tr, y_tr, x_val, y_val)
    counts = np.bincount(y_all, minlength=10)
    pd.DataFrame({"класс": C.CLASS_NAMES, "обучающих": counts, "тестовых": np.bincount(y_test, minlength=10)}
                 ).to_csv(RES / "class_counts.csv", index=False)
    print(f"Обучающая {len(x_tr)}, валидационная {len(x_val)}, тестовая {len(x_test)}")

    # ---- основная модель
    keras.utils.set_random_seed(C.SEED)
    model = build_model("cnn")
    lines = []
    model.summary(print_fn=lambda s, **kw: lines.append(s))
    (RES / "model_summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    rows = []
    for layer in model.layers:
        try:
            shape = str(tuple(layer.output.shape[1:]))
        except Exception:
            shape = ""
        rows.append({"слой": layer.name, "тип": type(layer).__name__, "выход": shape,
                     "параметров": layer.count_params()})
    pd.DataFrame(rows).to_csv(RES / "layers.csv", index=False)

    hist, secs = fit(model, data, args.epochs)
    pd.DataFrame(hist).to_csv(RES / "history.csv", index_label="epoch")
    C.plot_history(hist, RES / "fig_history.png")

    # ---- проверка на тестовой выборке и сохранение
    probs = model.predict(x_test, batch_size=256, verbose=0)
    pred = probs.argmax(axis=1)
    test_acc = float((pred == y_test).mean())
    test_loss = float(-np.log(np.maximum(probs[np.arange(len(y_test)), y_test], 1e-12)).mean())
    cm = C.confusion_matrix(y_test, pred)
    prec, rec, f1 = C.per_class_metrics(cm)
    pd.DataFrame(cm, index=C.CLASS_NAMES, columns=C.CLASS_NAMES).to_csv(RES / "confusion_matrix.csv")
    pd.DataFrame({"класс": C.CLASS_NAMES, "объектов": cm.sum(axis=1), "precision": prec, "recall": rec,
                  "F1": f1}).to_csv(RES / "per_class.csv", index=False)
    C.plot_confusion(cm, RES / "fig_confusion.png")
    C.plot_examples(x_test, y_test, pred, RES / "fig_examples.png", title="Примеры классификации тестовых изображений")
    C.plot_errors(x_test, y_test, probs, RES / "fig_errors.png")
    first_conv = next(l for l in model.layers if isinstance(l, layers.Conv2D))
    C.plot_filters(first_conv.get_weights()[0], RES / "fig_filters.png")

    model.save(MODEL_DIR / "fashion_cnn.keras")
    # проверка: сохранённая модель после загрузки даёт те же ответы
    reloaded = keras.models.load_model(MODEL_DIR / "fashion_cnn.keras")
    same = bool(np.allclose(reloaded.predict(x_test[:500], verbose=0), probs[:500], atol=1e-4))
    size_kb = (MODEL_DIR / "fashion_cnn.keras").stat().st_size / 1024
    best = int(np.argmin(hist["val_loss"])) + 1
    info = {"test_accuracy": test_acc, "test_loss": test_loss, "epochs_run": len(hist["loss"]),
            "best_epoch": best, "train_seconds": secs, "params": int(model.count_params()),
            "val_accuracy_best": float(hist["val_accuracy"][best - 1]),
            "train_accuracy_best": float(hist["accuracy"][best - 1]),
            "model_size_kb": size_kb, "reload_identical": same,
            "n_train": len(x_tr), "n_val": len(x_val), "n_test": len(x_test),
            "keras": keras.__version__, "backend": keras.backend.backend(), "seed": C.SEED,
            "batch_size": BATCH, "optimizer": "Adam(lr=0.001)"}
    (RES / "metrics.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nТочность на тестовой выборке: {test_acc:.4f}  (потери {test_loss:.4f})")
    print(f"Модель сохранена: model/fashion_cnn.keras ({size_kb:.0f} КБ); после загрузки ответы совпадают: {same}")

    # ---- сравнение архитектур
    if not args.no_compare:
        rows = []
        for kind in ["mlp", "cnn_small", "cnn_nodrop", "cnn"]:
            for s in range(args.seeds):
                keras.utils.set_random_seed(100 + s)
                m = build_model(kind)
                h, t = fit(m, data, args.compare_epochs, verbose=0)
                _, acc = m.evaluate(x_test, y_test, batch_size=256, verbose=0)
                _, vacc = m.evaluate(x_val, y_val, batch_size=256, verbose=0)
                _, tracc = m.evaluate(x_tr[:10000], y_tr[:10000], batch_size=256, verbose=0)
                rows.append({"модель": kind, "seed": 100 + s, "параметров": m.count_params(),
                             "эпох": len(h["loss"]), "время_с": t, "точность_обуч": tracc,
                             "точность_валид": vacc, "точность_тест": acc})
                print(f"{kind} seed={100 + s}: test acc {acc:.4f}, эпох {len(h['loss'])}, {t:.0f} с")
                pd.DataFrame(rows).to_csv(RES / "compare_runs.csv", index=False)
        runs = pd.DataFrame(rows)
        summ = runs.groupby("модель", sort=False).agg(
            параметров=("параметров", "first"), эпох=("эпох", "mean"), время_с=("время_с", "mean"),
            точность_обуч=("точность_обуч", "mean"), точность_валид=("точность_валид", "mean"),
            точность_тест=("точность_тест", "mean"), std_тест=("точность_тест", "std")).reset_index()
        summ.to_csv(RES / "compare.csv", index=False)
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.5, 3.8))
        ax.bar(summ["модель"], summ["точность_тест"], yerr=summ["std_тест"].fillna(0), capsize=4)
        lo = max(0.0, summ["точность_тест"].min() - 0.03)
        ax.set_ylim(lo, 1.0)
        ax.set_ylabel("Точность на тестовой выборке")
        for i, v in enumerate(summ["точность_тест"]):
            ax.text(i, v + 0.003, f"{v:.3f}", ha="center", fontsize=9)
        plt.tight_layout()
        plt.savefig(RES / "fig_compare.png")
        plt.close()
        print(summ.round(4).to_string())


if __name__ == "__main__":
    main()
