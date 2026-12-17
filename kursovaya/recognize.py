"""Распознавание рукописных цифр обученной моделью.

Использование из командной строки:
    python recognize.py image1.png image2.jpg            ответ сети для каждого файла
    python recognize.py --folder digits/                 все изображения папки (имя файла вида *_label7.png
                                                         или родительская папка 0..9 задают истинную цифру)
    python recognize.py img.png --save-figure out.png    сохранить рисунок «вход – предобработка – вероятности»
Из программы:
    from recognize import Recognizer
    r = Recognizer("model/mnist_lenet_s.keras")
    res = r.predict(pil_image)          # {'digit': 7, 'confidence': 0.99, 'probs': [...], 'x28': ...}
"""
import argparse
import os
import re
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
from PIL import Image

import preprocess as P

BASE = Path(__file__).resolve().parent
DEFAULT_MODEL = BASE / "model" / "mnist_lenet_s.keras"
EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff"}


class Recognizer:
    """Модель + предобработка. Принимает изображения любого размера."""

    def __init__(self, model_path=DEFAULT_MODEL, model=None):
        if model is None:
            import keras
            if not Path(model_path).exists():
                raise FileNotFoundError(f"Файл модели не найден: {model_path}. Сначала выполните experiments.py")
            model = keras.models.load_model(model_path)
        self.model = model

    def _probs(self, x28):
        return np.asarray(self.model.predict(x28[None, :, :, None], verbose=0)[0])

    def predict(self, img, invert=None):
        """img – PIL-изображение или массив. Возвращает словарь с цифрой, уверенностью и вероятностями.
        Если на изображении нет цифры, поле 'digit' равно None."""
        try:
            x28 = P.to_mnist(img, invert=invert)
        except ValueError as e:
            return {"digit": None, "confidence": 0.0, "probs": np.zeros(10), "x28": None, "error": str(e)}
        p = self._probs(x28)
        return {"digit": int(p.argmax()), "confidence": float(p.max()), "probs": p, "x28": x28, "error": None}

    def predict_file(self, path, invert=None):
        return self.predict(Image.open(path), invert=invert)


def true_label(path):
    m = re.search(r"label(\d)", Path(path).stem)
    if m:
        return int(m.group(1))
    if Path(path).parent.name.isdigit():
        return int(Path(path).parent.name)
    return None


def main():
    ap = argparse.ArgumentParser(description="Распознавание рукописных цифр")
    ap.add_argument("images", nargs="*", help="файлы изображений")
    ap.add_argument("--folder", help="папка с изображениями")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--invert", dest="invert", action="store_true", default=None, help="принудительно: тёмная цифра на светлом фоне")
    ap.add_argument("--no-invert", dest="invert", action="store_false", help="принудительно: светлая цифра на тёмном фоне")
    ap.add_argument("--save-figure", metavar="PNG", help="сохранить рисунок с результатом (для первых 12 файлов)")
    args = ap.parse_args()
    files = [Path(f) for f in args.images]
    if args.folder:
        files += sorted(p for p in Path(args.folder).rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        ap.error("не указаны изображения")
    rec = Recognizer(args.model)
    ok = n_lab = 0
    results = []
    for f in files:
        r = rec.predict_file(f, args.invert)
        results.append((f, r))
        if r["digit"] is None:
            print(f"{f}: цифра не найдена ({r['error']})")
            continue
        top = np.argsort(-r["probs"])[:3]
        line = f"{f}: {r['digit']} (уверенность {r['confidence']:.2f}); топ-3: " + ", ".join(f"{k}:{r['probs'][k]:.2f}" for k in top)
        t = true_label(f)
        if t is not None:
            n_lab += 1
            ok += int(t == r["digit"])
            line += f"  [верно: {t}]" if t != r["digit"] else "  ✓"
        print(line)
    if n_lab:
        print(f"\nТочность на файлах с известной цифрой: {ok}/{n_lab} = {ok / n_lab:.3f}")
    if args.save_figure:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        sel = [(f, r) for f, r in results if r["digit"] is not None][:12]
        fig, axes = plt.subplots(len(sel), 3, figsize=(8, 2.1 * len(sel)), squeeze=False)
        for i, (f, r) in enumerate(sel):
            axes[i, 0].imshow(Image.open(f).convert("L"), cmap="gray")
            axes[i, 0].set_title(Path(f).name, fontsize=8)
            axes[i, 1].imshow(r["x28"], cmap="gray_r")
            axes[i, 1].set_title("после предобработки", fontsize=8)
            axes[i, 2].bar(range(10), r["probs"])
            axes[i, 2].set_xticks(range(10))
            axes[i, 2].set_title(f"ответ: {r['digit']}", fontsize=8)
            axes[i, 0].axis("off")
            axes[i, 1].axis("off")
        plt.tight_layout()
        plt.savefig(args.save_figure, dpi=110)
        print("Рисунок сохранён:", args.save_figure)


if __name__ == "__main__":
    main()
