"""Лабораторная работа №6. Проверка точности сохранённой свёрточной сети.

Программа загружает модель из файла и позволяет проверить её на разных данных:

  python check.py --test                    тестовая выборка Fashion-MNIST (10 000 изображений)
  python check.py --image a.png b.jpg       классификация отдельных файлов-изображений
  python check.py --folder my_images        точность на своих изображениях: папка с подпапками-классами
                                            (T-shirt_top, Trouser, ... или 0..9)
  python check.py --npz data.npz            массивы x (N,28,28) и y (N,) в формате .npz
  python check.py --export samples 10       сохранить по 10 тестовых изображений каждого класса в папку samples
                                            (затем: python check.py --folder samples)

Параметр --model задаёт файл модели (по умолчанию model/fashion_cnn.keras).
Для фотографий (тёмный предмет на светлом фоне) инверсия цветов включается автоматически;
--invert / --no-invert задают её принудительно.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np

import common as C

BASE = Path(__file__).resolve().parent


def load_fashion_test():
    import keras
    (_, _), (x_test, y_test) = keras.datasets.fashion_mnist.load_data()
    return x_test, y_test


def report(y_true, probs, title):
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).mean()
    print(f"\n{title}: объектов {len(y_true)}, точность (accuracy) = {acc:.4f}")
    cm = C.confusion_matrix(y_true, pred)
    prec, rec, f1 = C.per_class_metrics(cm)
    print(f"{'класс':<14}{'объектов':>9}{'precision':>11}{'recall':>9}{'F1':>8}")
    for i, name in enumerate(C.CLASS_NAMES):
        if cm[i].sum():
            print(f"{name:<14}{cm[i].sum():>9}{prec[i]:>11.3f}{rec[i]:>9.3f}{f1[i]:>8.3f}")
    return acc


def main():
    ap = argparse.ArgumentParser(description="Проверка сохранённой модели Fashion-MNIST")
    ap.add_argument("--model", default=str(BASE / "model" / "fashion_cnn.keras"))
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--test", action="store_true", help="тестовая выборка Fashion-MNIST")
    g.add_argument("--image", nargs="+", metavar="FILE", help="файлы изображений")
    g.add_argument("--folder", metavar="DIR", help="папка с подпапками-классами")
    g.add_argument("--npz", metavar="FILE", help=".npz-файл с массивами x и y")
    g.add_argument("--export", nargs=2, metavar=("DIR", "N"), help="сохранить N тестовых изображений каждого класса")
    ap.add_argument("--invert", dest="invert", action="store_true", default=None)
    ap.add_argument("--no-invert", dest="invert", action="store_false")
    ap.add_argument("--save-figure", metavar="PNG", help="сохранить сетку изображений с ответами сети")
    args = ap.parse_args()

    if args.export:                                   # не требует модели
        from PIL import Image
        out, n = Path(args.export[0]), int(args.export[1])
        x, y = load_fashion_test()
        for k, name in enumerate(C.CLASS_NAMES):
            d = out / name.replace("/", "_").replace(" ", "_")
            d.mkdir(parents=True, exist_ok=True)
            for j, i in enumerate(np.where(y == k)[0][:n]):
                Image.fromarray(x[i]).save(d / f"{j:03d}.png")
        print(f"Сохранено {n * 10} изображений в {out}")
        return

    import keras
    if not Path(args.model).exists():
        raise SystemExit(f"Файл модели не найден: {args.model}. Сначала выполните train.py")
    model = keras.models.load_model(args.model)
    print(f"Модель загружена: {args.model} ({model.count_params()} параметров)")

    if args.test:
        x, y = load_fashion_test()
        x = C.prepare(x)
        probs = model.predict(x, batch_size=256, verbose=0)
        report(y, probs, "Тестовая выборка Fashion-MNIST")
    elif args.npz:
        d = np.load(args.npz)
        x, y = d["x"], d["y"]
        if x.dtype == np.uint8:                      # «сырые» пиксели 0..255
            x = C.prepare(x)
        else:                                        # уже нормированные значения 0..1
            x = np.asarray(x, dtype="float32")
            x = x[..., None] if x.ndim == 3 else x
        probs = model.predict(x, batch_size=256, verbose=0)
        report(y, probs, f"Данные из {args.npz}")
    elif args.folder:
        x, y, files = C.folder_dataset(args.folder, args.invert)
        probs = model.predict(x, batch_size=256, verbose=0)
        report(y, probs, f"Изображения из папки {args.folder}")
        for i in np.where(probs.argmax(axis=1) != y)[0][:20]:
            print(f"  ошибка: {files[i]} -> {C.CLASS_NAMES[probs[i].argmax()]} (верно: {C.CLASS_NAMES[y[i]]})")
    else:
        x = np.stack([C.load_image(f, args.invert) for f in args.image])
        probs = model.predict(x, verbose=0)
        for f, p in zip(args.image, probs):
            top = np.argsort(-p)[:3]
            print(f"{f}: " + ", ".join(f"{C.CLASS_NAMES[k]} ({p[k]:.2f})" for k in top))
        y = None
    if args.save_figure:
        pred = probs.argmax(axis=1)
        idx = np.arange(min(len(x), 30))
        C.show_grid(x, pred if y is None else y, pred, idx, args.save_figure, "Ответы сети", probs=probs)
        print("Рисунок сохранён:", args.save_figure)


if __name__ == "__main__":
    main()
