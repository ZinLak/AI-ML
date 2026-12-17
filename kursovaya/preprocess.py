"""Предобработка изображения цифры для сети, обученной на MNIST.

Изображения MNIST получены так: цифра нормирована по размеру так, чтобы вписываться в рамку
20x20 пикселей с сохранением пропорций (с антиалиасингом, поэтому есть оттенки серого), затем
помещена в поле 28x28 так, чтобы центр масс пикселей совпал с центром поля. Предмет светлый
на тёмном фоне. Любое «внешнее» изображение (рисунок на холсте, фотография листа бумаги)
необходимо привести к такому же виду, иначе точность сети резко падает.

Модуль зависит только от numpy и Pillow.
"""
import numpy as np
from PIL import Image

BOX = 20            # размер рамки, в которую вписывается цифра
SIZE = 28           # размер итогового изображения


def _to_gray(img):
    """PIL-изображение или массив (H, W) / (H, W, C) -> float32 (H, W) в диапазоне 0..255."""
    if isinstance(img, Image.Image):
        if img.mode in ("RGBA", "LA", "P"):
            rgba = img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))   # прозрачность -> белый фон
            img = Image.alpha_composite(bg, rgba)
        return np.asarray(img.convert("L"), dtype="float32")
    a = np.asarray(img, dtype="float32")
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2) if a.shape[2] >= 3 else a[..., 0]
    if a.ndim != 2:
        raise ValueError("ожидалось изображение (H, W) или (H, W, C)")
    if a.max() <= 1.0:                    # значения 0..1
        a = a * 255.0
    return a


def _fit_background(a, iters=4):
    """Робастная оценка фона в виде плоскости z = c0 + c1*x + c2*y (учитывает перепад яркости).

    Плоскость подгоняется методом наименьших квадратов по прореженной сетке пикселей; на каждой
    итерации отбрасываются пиксели с большой невязкой (штрихи цифры). Возвращает (фон, sigma),
    где sigma – оценка стандартного отклонения шума фона (по медианному абсолютному отклонению).
    """
    h, w = a.shape
    st = max(1, min(h, w) // 48)
    ys, xs = np.mgrid[0:h:st, 0:w:st]
    z = a[0:h:st, 0:w:st].ravel()
    A = np.stack([np.ones(z.size), xs.ravel() / w, ys.ravel() / h], axis=1)
    keep = np.ones(z.size, dtype=bool)
    coef = np.zeros(3)
    sigma = 0.0
    for _ in range(iters):
        coef, *_r = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        res = z - A @ coef
        sigma = 1.4826 * float(np.median(np.abs(res[keep] - np.median(res[keep]))))
        keep = np.abs(res) < max(3.0 * sigma, 2.0)
        if keep.sum() < 10:
            break
    yy, xx = np.mgrid[0:h, 0:w]
    plane = coef[0] + coef[1] * xx / w + coef[2] * yy / h
    return plane.astype("float32"), sigma


def to_mnist(img, invert=None, rel_threshold=0.25, return_info=False):
    """Приводит изображение цифры произвольного размера к формату MNIST.

    img            PIL-изображение или массив numpy (оттенки серого / RGB, uint8 или 0..1).
    invert         True – предмет тёмный на светлом фоне (инвертировать); False – не менять;
                   None – определить автоматически по яркости рамки изображения.
    rel_threshold  порог (доля от максимальной яркости после вычитания фона), выше которого
                   пиксель считается принадлежащим цифре; нужен для определения рамки цифры.
    Этапы: полярность -> вычитание фона (плоскость) и подавление шума -> рамка цифры (без мелких
    изолированных пятен) -> вписывание в 20x20 -> центрирование по центру масс в поле 28x28.
    Возвращает массив float32 (28, 28) со значениями 0..1 (при return_info=True ещё и словарь
    с параметрами преобразования). Если на изображении нет цифры, бросает ValueError.
    """
    a = _to_gray(img)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    if invert is None:
        invert = float(np.median(border)) > 127.0
    if invert:
        a = 255.0 - a
    plane, sigma = _fit_background(a)
    a = np.clip(a - plane, 0, None)                      # вычитаем фон
    if sigma > 0 and min(a.shape) >= 56:                 # лёгкое сглаживание шума на больших кадрах
        from scipy import ndimage as ndi
        a = ndi.gaussian_filter(a, sigma=min(a.shape) / 150.0)
        sigma = sigma / (2.0 * np.sqrt(np.pi) * min(a.shape) / 150.0)
    a = np.where(a > 2.0 * sigma, a, 0.0)                # значения в пределах шума -> 0
    peak = float(a.max())
    if peak < max(8.0, 5.0 * sigma):                     # нет контраста выше шума
        raise ValueError("на изображении не найдено цифры (нет контраста)")
    a = a / peak
    mask = a > rel_threshold
    from scipy import ndimage as ndi
    lab, n = ndi.label(mask, structure=np.ones((3, 3)))
    if n > 1:                                            # убираем мелкие изолированные пятна
        areas = ndi.sum(mask, lab, index=np.arange(1, n + 1))
        min_area = max(2, int(0.003 * mask.size))
        keep_ids = [i + 1 for i, ar in enumerate(areas) if ar >= min_area]
        if not keep_ids:
            keep_ids = [int(np.argmax(areas)) + 1]
        mask = np.isin(lab, keep_ids)
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = (a * mask)[y0:y1, x0:x1] if n > 1 else a[y0:y1, x0:x1]
    h, w = crop.shape
    k = BOX / max(h, w)
    nh, nw = max(1, int(round(h * k))), max(1, int(round(w * k)))
    small = Image.fromarray((crop * 255).astype("uint8")).resize((nw, nh), Image.LANCZOS)
    small = np.asarray(small, dtype="float32") / 255.0
    # центр масс в рамке -> центр поля 28x28
    tot = small.sum()
    yy, xx = np.mgrid[0:nh, 0:nw]
    cy, cx = (yy * small).sum() / tot, (xx * small).sum() / tot
    oy, ox = int(round(SIZE / 2 - 0.5 - cy)), int(round(SIZE / 2 - 0.5 - cx))
    oy, ox = min(max(oy, 0), SIZE - nh), min(max(ox, 0), SIZE - nw)
    out = np.zeros((SIZE, SIZE), dtype="float32")
    out[oy:oy + nh, ox:ox + nw] = small
    if return_info:
        return out, {"inverted": bool(invert), "bbox": (int(y0), int(y1), int(x0), int(x1)),
                     "scale": float(k), "offset": (oy, ox), "noise_sigma": float(sigma)}
    return out


def naive_resize(img, invert=None):
    """Для сравнения: простое масштабирование всего кадра до 28x28 без поиска рамки и центрирования
    (с той же нормировкой полярности и фона)."""
    a = _to_gray(img)
    bg = float(np.median(np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])))
    if invert is None:
        invert = bg > 127.0
    if invert:
        a, bg = 255.0 - a, 255.0 - bg
    a = np.clip(a - bg, 0, None)
    a = a / max(float(a.max()), 1e-6)
    im = Image.fromarray((a * 255).astype("uint8")).resize((SIZE, SIZE), Image.LANCZOS)
    return np.asarray(im, dtype="float32") / 255.0


def center_of_mass(x):
    """Координаты центра масс (y, x) изображения."""
    yy, xx = np.mgrid[0:x.shape[0], 0:x.shape[1]]
    s = x.sum()
    return (yy * x).sum() / s, (xx * x).sum() / s
