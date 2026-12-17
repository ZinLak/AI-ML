"""Имитация «внешних» условий для проверки системы: рисунок на холсте и геометрические искажения.

Используется в экспериментах (раздел «Устойчивость») и в тестах. Зависит от numpy, Pillow, scipy.
"""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def perturb(x28, rng, max_shift=0.0, max_rot=0.0, scale_range=(1.0, 1.0), noise=0.0):
    """Случайное аффинное искажение одного изображения 28x28 (float 0..1) вокруг его центра.

    max_shift – максимальный сдвиг по каждой оси в пикселях; max_rot – угол в градусах;
    scale_range – диапазон масштаба; noise – стандартное отклонение гауссова шума.
    """
    ang = np.deg2rad(rng.uniform(-max_rot, max_rot))
    s = rng.uniform(*scale_range)
    c, sn = np.cos(ang), np.sin(ang)
    m = np.array([[c, -sn], [sn, c]]) / s              # обратное отображение: выход -> вход
    centre = np.array([13.5, 13.5])
    shift = rng.uniform(-max_shift, max_shift, 2)
    offset = centre - m @ (centre + shift)
    y = ndi.affine_transform(x28, m, offset=offset, order=1, mode="constant", cval=0.0)
    if noise > 0:
        y = y + rng.normal(0, noise, y.shape)
    return np.clip(y, 0, 1).astype("float32")


def perturb_batch(x, seed, **kw):
    """Применяет perturb ко всем изображениям (N, 28, 28[, 1]); результат той же формы."""
    rng = np.random.RandomState(seed)
    shp = x.shape
    xs = x.reshape(len(x), 28, 28)
    out = np.stack([perturb(im, rng, **kw) for im in xs])
    return out.reshape(shp)


def draw_on_canvas(x28, rng, canvas=200, side=(70, 170), invert=False, noise=0.0, gradient=0.0):
    """Помещает цифру (28x28, светлая на тёмном) на холст canvas x canvas.

    Размер цифры на холсте и её положение выбираются случайно; invert=True даёт «чёрную по белому»
    (как рисунок на экране или фото листа), noise – шум фона, gradient – линейный перепад яркости.
    Возвращает uint8 (canvas, canvas).
    """
    s = int(rng.uniform(*side))
    big = Image.fromarray((x28 * 255).astype("uint8")).resize((s, s), Image.BICUBIC)
    big = np.asarray(big, dtype="float32") / 255.0
    cv = np.zeros((canvas, canvas), dtype="float32")
    oy = rng.randint(0, canvas - s + 1)
    ox = rng.randint(0, canvas - s + 1)
    cv[oy:oy + s, ox:ox + s] = big
    cv = 40.0 * 0 + cv * 255.0
    if gradient > 0:
        g = np.linspace(0, gradient * 255, canvas)[None, :] * np.ones((canvas, 1))
        cv = cv * (1 - gradient * 0.5) + g
    if noise > 0:
        cv = cv + rng.normal(0, noise * 255, cv.shape)
    cv = np.clip(cv, 0, 255)
    if invert:
        cv = 255 - cv
    return cv.astype("uint8")
