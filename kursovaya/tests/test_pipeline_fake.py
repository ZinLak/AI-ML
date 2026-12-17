"""Проверка логики experiments.py без Keras: вместо Keras подставляется простая модель sklearn.

Проверяется, что все стадии выполняются, создают нужные файлы и корректно возобновляются.
Точность подставной модели не имеет отношения к результатам работы.
"""
import os
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import experiments as E


class FakeBackend:
    """Подставная реализация интерфейса KerasBackend на основе sklearn (для отладки логики)."""

    def info(self):
        return {"keras": "fake", "backend": "sklearn"}

    def load_mnist(self):
        from PIL import Image
        from sklearn.datasets import load_digits
        d = load_digits()
        imgs = []
        for a in d.images:
            im = Image.fromarray((a / 16.0 * 255).astype("uint8")).resize((20, 20), Image.BICUBIC)
            canvas = np.zeros((28, 28), dtype="uint8")
            canvas[4:24, 4:24] = np.asarray(im)
            imgs.append(canvas)
        x, y = np.stack(imgs), d.target
        idx = np.random.RandomState(0).permutation(len(x))
        x, y = x[idx], y[idx]
        return x[:1500], y[:1500], x[1500:], y[1500:]

    def set_seed(self, seed):
        self.seed = seed

    def build(self, spec):
        from sklearn.neural_network import MLPClassifier
        h = {"mlp": 16, "lenet5": 24}.get(spec["arch"], 32 if spec.get("act") == "relu" else 20)
        return {"spec": spec, "clf": MLPClassifier((h,), random_state=self.seed, learning_rate_init=0.01)}

    def fit(self, model, data, epochs, batch, patience=3, verbose=0):
        x_tr, y_tr, x_val, y_val = data
        clf = model["clf"]
        hist = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}
        best, bad = 1e9, 0
        for _ in range(epochs):
            clf.partial_fit(x_tr.reshape(len(x_tr), -1), y_tr, classes=np.arange(10))
            for nm, (x, y) in {"": (x_tr, y_tr), "val_": (x_val, y_val)}.items():
                p = np.clip(clf.predict_proba(x.reshape(len(x), -1)), 1e-9, 1)
                hist[nm + "loss"].append(float(-np.log(p[np.arange(len(y)), y]).mean()))
                hist[nm + "accuracy"].append(float((p.argmax(1) == y).mean()))
            if hist["val_loss"][-1] < best - 1e-4:
                best, bad = hist["val_loss"][-1], 0
            else:
                bad += 1
                if bad >= patience:
                    break
        return hist

    def predict(self, model, x):
        return model["clf"].predict_proba(x.reshape(len(x), -1))

    def predict_one(self, model, x):
        return self.predict(model, x[None])[0]

    def count_params(self, model):
        return int(sum(w.size for w in model["clf"].coefs_) + sum(b.size for b in model["clf"].intercepts_))

    def save(self, model, path):
        with open(path, "wb") as f:
            pickle.dump(model, f)

    def load(self, path):
        with open(path, "rb") as f:
            return pickle.load(f)

    def first_conv_kernels(self, model):
        return np.random.RandomState(0).randn(5, 5, 1, 6)

    def first_conv_activations(self, model, x):
        return np.random.RandomState(0).rand(len(x), 28, 28, 6)

    def summary_lines(self, model):
        return ["fake model"]

    def layer_rows(self, model):
        return [{"слой": "fake", "тип": "Fake", "выход": "(10,)", "параметров": self.count_params(model)}]


class TestPipeline(unittest.TestCase):
    def test_all_stages_and_resume(self):
        with tempfile.TemporaryDirectory() as td:
            E.RES, E.MODEL_DIR = Path(td) / "results", Path(td) / "model"
            argv = ["--quick", "--system-n", "200"]
            E.main(FakeBackend(), argv)
            for f in ["class_counts.csv", "data_stats.json", "fig_samples.png", "ablation_runs.csv", "ablation.csv",
                      "fig_ablation.png", "hyper_runs.csv", "hyper.csv", "fig_hyper.png", "history.csv",
                      "fig_history.png", "confusion_matrix.csv", "per_class.csv", "fig_confusion.png",
                      "fig_errors.png", "fig_kernels.png", "fig_activations.png", "metrics.json", "layers.csv",
                      "aug_runs.csv", "aug.csv", "fig_aug.png", "system.csv", "fig_system_examples.png",
                      "system_files.json", "top_confusions.csv"]:
                self.assertTrue((E.RES / f).exists(), f)
            self.assertTrue((E.MODEL_DIR / "mnist_lenet_s.keras").exists())
            self.assertTrue((E.MODEL_DIR / "mnist_lenet_s_aug.keras").exists())
            import pandas as pd
            n_before = len(pd.read_csv(E.RES / "ablation_runs.csv"))
            self.assertEqual(n_before, len(E.ABLATION) * 2)
            # повторный запуск не добавляет строк
            E.main(FakeBackend(), ["--quick", "--stages", "ablation"])
            self.assertEqual(len(pd.read_csv(E.RES / "ablation_runs.csv")), n_before)
            sysdf = pd.read_csv(E.RES / "system.csv")
            self.assertEqual(len(sysdf), 3 * 2 * 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
