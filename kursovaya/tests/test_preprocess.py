"""Модульные тесты предобработки (python -m unittest discover -s tests -v). Keras не нужен."""
import os
import sys
import unittest

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import preprocess as P
import simulate as S

FONTS = [f for f in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                     "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
                     "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"] if os.path.exists(f)]


def render(ch, size=100, canvas=200, pos=(50, 40), dark_on_light=True, font_idx=0):
    """Рисует символ шрифтом на холсте: «чёрное по белому» или наоборот."""
    bg, fg = (255, 0) if dark_on_light else (0, 255)
    im = Image.new("L", (canvas, canvas), bg)
    f = ImageFont.truetype(FONTS[font_idx % len(FONTS)], size)
    ImageDraw.Draw(im).text(pos, ch, fill=fg, font=f)
    return im


class TestToMnist(unittest.TestCase):
    def test_shape_dtype_range(self):
        x = P.to_mnist(render("7"))
        self.assertEqual(x.shape, (28, 28))
        self.assertEqual(x.dtype, np.float32)
        self.assertGreaterEqual(x.min(), 0.0)
        self.assertLessEqual(x.max(), 1.0)
        self.assertGreater(x.max(), 0.9)                       # есть яркие пиксели цифры

    def test_fits_20x20_box(self):
        x = P.to_mnist(render("8", size=140, pos=(30, 20)))
        ys, xs = np.nonzero(x > 0.05)
        self.assertLessEqual(ys.max() - ys.min() + 1, 21)
        self.assertLessEqual(xs.max() - xs.min() + 1, 21)

    def test_center_of_mass(self):
        for ch in "0123456789":
            cy, cx = P.center_of_mass(P.to_mnist(render(ch)))
            self.assertLess(abs(cy - 13.5), 0.8, ch)
            self.assertLess(abs(cx - 13.5), 0.8, ch)

    def test_polarity_invariance(self):
        a = P.to_mnist(render("4", dark_on_light=True))
        b = P.to_mnist(render("4", dark_on_light=False))
        self.assertLess(np.abs(a - b).mean(), 0.01)

    def test_translation_invariance(self):
        a = P.to_mnist(render("5", pos=(20, 10)))
        b = P.to_mnist(render("5", pos=(70, 60)))
        self.assertLess(np.abs(a - b).mean(), 0.02)

    def test_scale_invariance(self):
        a = P.to_mnist(render("3", size=70, pos=(60, 60)))
        b = P.to_mnist(render("3", size=150, pos=(30, 10)))
        other = P.to_mnist(render("8", size=150, pos=(30, 10)))
        d_same, d_other = np.abs(a - b).mean(), np.abs(a - other).mean()
        self.assertLess(d_same, 0.06)
        self.assertLess(d_same, 0.5 * d_other)                  # масштаб влияет меньше, чем смена цифры

    def test_input_types(self):
        im = render("2")
        base = P.to_mnist(im)
        arr = np.asarray(im)
        self.assertTrue(np.allclose(base, P.to_mnist(arr)))
        self.assertTrue(np.allclose(base, P.to_mnist(arr.astype("float32") / 255.0), atol=1e-5))
        rgb = np.stack([arr] * 3, axis=-1)
        self.assertTrue(np.allclose(base, P.to_mnist(rgb)))
        self.assertTrue(np.allclose(base, P.to_mnist(im.convert("RGB"))))

    def test_transparent_png_is_white_background(self):
        rgba = Image.new("RGBA", (120, 120), (0, 0, 0, 0))
        ImageDraw.Draw(rgba).ellipse((30, 20, 90, 100), outline=(0, 0, 0, 255), width=8)
        x = P.to_mnist(rgba)
        self.assertGreater(x.max(), 0.9)

    def test_background_gradient(self):
        base = np.asarray(render("6"), dtype="float32")
        grad = np.linspace(0, 60, base.shape[1])[None, :]
        noisy = np.clip(base - grad * (base > 128), 0, 255)       # светлый фон темнеет слева направо
        clean = P.to_mnist(render("6"))
        out = P.to_mnist(noisy)
        self.assertLess(np.abs(clean - out).mean(), 0.05)

    def test_idempotent_on_mnist_like(self):
        x = P.to_mnist(render("9"))
        y = P.to_mnist(x)
        self.assertLess(np.abs(x - y).mean(), 0.02)

    def test_empty_image_raises(self):
        with self.assertRaises(ValueError):
            P.to_mnist(np.full((60, 60), 200, dtype="uint8"))
        with self.assertRaises(ValueError):
            P.to_mnist(np.zeros((60, 60), dtype="uint8"))

    def test_very_small_input(self):
        a = np.zeros((9, 9), dtype="uint8")
        a[2:7, 4] = 255
        x = P.to_mnist(a)
        self.assertEqual(x.shape, (28, 28))

    def test_all_fonts_all_digits(self):
        for fi in range(len(FONTS)):
            for ch in "0123456789":
                x = P.to_mnist(render(ch, font_idx=fi))
                self.assertGreater(x.sum(), 20.0, f"{ch} font {fi}")


class TestSimulate(unittest.TestCase):
    def setUp(self):
        self.x = P.to_mnist(render("7"))

    def test_identity_perturbation(self):
        y = S.perturb(self.x, np.random.RandomState(0))
        self.assertLess(np.abs(y - self.x).max(), 1e-4)

    def test_shift_changes_center_of_mass(self):
        rng = np.random.RandomState(1)
        moved = [P.center_of_mass(S.perturb(self.x, rng, max_shift=4)) for _ in range(30)]
        d = np.abs(np.array(moved) - np.array(P.center_of_mass(self.x))).max()
        self.assertGreater(d, 1.0)
        self.assertLess(d, 5.0)

    def test_perturb_batch_shape_and_determinism(self):
        xb = np.stack([self.x] * 5)[..., None]
        a = S.perturb_batch(xb, 3, max_shift=2, max_rot=10)
        b = S.perturb_batch(xb, 3, max_shift=2, max_rot=10)
        self.assertEqual(a.shape, xb.shape)
        self.assertTrue(np.array_equal(a, b))

    def test_canvas_noise_gradient_strong(self):
        rng = np.random.RandomState(11)
        errs = []
        for _ in range(30):
            cv = S.draw_on_canvas(self.x, rng, invert=True, noise=0.06, gradient=0.35)
            errs.append(np.abs(P.to_mnist(cv) - self.x).mean())
        self.assertLess(np.mean(errs), 0.08)
        self.assertLess(np.max(errs), 0.15)

    def test_canvas_roundtrip(self):
        rng = np.random.RandomState(5)
        for inv in (False, True):
            cv = S.draw_on_canvas(self.x, rng, invert=inv, noise=0.03, gradient=0.2)
            self.assertEqual(cv.shape, (200, 200))
            y = P.to_mnist(cv)
            self.assertLess(np.abs(y - self.x).mean(), 0.08, f"invert={inv}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
