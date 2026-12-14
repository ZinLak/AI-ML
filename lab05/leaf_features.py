"""Сегментация изображения листа и вычисление признаков формы, цвета и текстуры.

Функция ``extract_features(path)`` возвращает словарь признаков одного изображения.
Признаки подобраны инвариантными к повороту и масштабу изображения (за исключением
``rel_area`` — доли площади листа в кадре).
"""
import math

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage import color, filters, measure, morphology, transform


def segment(rgb):
    """Выделяет лист: расстояние в Lab до цвета фона (медиана рамки) + порог Оцу."""
    h, w, _ = rgb.shape
    lab = color.rgb2lab(rgb)
    b = max(3, int(0.04 * min(h, w)))
    ring = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                           lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(ring, axis=0)
    dist = filters.gaussian(np.linalg.norm(lab - bg, axis=2), 1)
    mask = dist > filters.threshold_otsu(dist)
    mask = morphology.remove_small_objects(mask, max_size=64)
    mask = ndi.binary_fill_holes(mask)
    mask = ndi.binary_opening(mask, structure=morphology.disk(2))
    lbl = measure.label(mask)
    if lbl.max() == 0:
        return mask
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    return lbl == sizes.argmax()


def _slog(x):
    return -np.log10(abs(x) + 1e-30)      # модуль: инвариантность к зеркальному отражению


def extract_features(path):
    rgb = np.asarray(Image.open(path).convert("RGB"))
    mask = segment(rgb)
    f = {}
    area = float(mask.sum())
    f["rel_area"] = area / mask.size

    # ---- форма: региональные характеристики
    rp = measure.regionprops(mask.astype(np.uint8))[0]
    f["aspect_pca"] = rp.axis_minor_length / rp.axis_major_length
    f["eccentricity"] = rp.eccentricity
    f["solidity"] = rp.solidity

    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    perim = cv2.arcLength(cnt, True)
    hull = cv2.convexHull(cnt)
    f["circularity"] = 4 * math.pi * area / perim ** 2
    f["perim_ratio"] = perim / cv2.arcLength(hull, True)      # «изрезанность» края
    (cx, cy), (rw, rh), _ = cv2.minAreaRect(cnt)
    f["rect_elong"] = max(rw, rh) / max(min(rw, rh), 1e-9)
    f["rect_fill"] = area / max(rw * rh, 1e-9)

    # дефекты выпуклости: число глубоких «впадин» (края листа, лопасти)
    eq_d = math.sqrt(4 * area / math.pi)
    n_def, depth_sum = 0, 0.0
    hidx = cv2.convexHull(cnt, returnPoints=False)
    try:
        defects = cv2.convexityDefects(cnt, hidx)
    except cv2.error:
        defects = None
    if defects is not None:
        d = defects.reshape(-1, 4)[:, 3] / 256.0 / eq_d
        n_def = int((d > 0.02).sum())
        depth_sum = float(d.sum())
    f["n_defects"] = n_def
    f["defect_depth"] = depth_sum

    # ---- моменты Ху (логарифмическая шкала)
    hu = cv2.HuMoments(cv2.moments(mask.astype(np.uint8), binaryImage=True)).ravel()
    for i in range(6):
        f[f"hu{i + 1}"] = _slog(hu[i])

    # ---- радиальная сигнатура и фурье-дескрипторы
    pts = cnt[:, 0, :].astype(float)
    pts_c = pts - pts.mean(axis=0)
    r = np.hypot(pts_c[:, 0], pts_c[:, 1])
    rr = np.interp(np.linspace(0, len(r) - 1, 256), np.arange(len(r)), r)
    rr = rr / rr.mean()
    f["radial_std"] = rr.std()
    f["radial_minmax"] = rr.min() / rr.max()
    spec = np.abs(np.fft.rfft(rr - rr.mean())) / len(rr)
    for k in range(1, 6):
        f[f"fd{k}"] = spec[k]
    f["fd_hf"] = spec[6:40].sum()                        # высокочастотная часть: зубчатость края

    # ---- профиль ширины вдоль главной оси (положение наибольшей ширины, форма основания/вершины)
    ang = math.degrees(rp.orientation)
    rot = transform.rotate(mask.astype(float), -ang, resize=True, order=0) > 0.5
    ys, xs = np.nonzero(rot)
    sub = rot[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    if sub.shape[1] > sub.shape[0]:
        sub = sub.T
    widths = sub.sum(axis=1).astype(float)               # ширина по длине листа
    bins = np.array_split(widths, 5)
    wmax = widths.max()
    prof = np.array([b.mean() for b in bins]) / wmax
    # зеркальная инвариантность: направление «основание–вершина» выбираем так, чтобы
    # более широкая половина шла первой
    if prof[:2].sum() < prof[3:].sum():
        prof = prof[::-1]
    for i, v in enumerate(prof):
        f[f"width{i + 1}"] = v
    f["wmax_pos"] = abs(widths.argmax() / len(widths) - 0.5) * 2   # смещение максимума ширины от середины

    # ---- цвет (только внутри листа, без пограничного слоя)
    inner = ndi.binary_erosion(mask, structure=morphology.disk(4))
    if inner.sum() < 50:
        inner = mask
    lab = color.rgb2lab(rgb)[inner]
    hsv = color.rgb2hsv(rgb)[inner]
    for i, n in enumerate("Lab"):
        f[f"mean_{n}"] = lab[:, i].mean()
        f[f"std_{n}"] = lab[:, i].std()
    f["mean_S"] = hsv[:, 1].mean()
    f["mean_V"] = hsv[:, 2].mean()
    hh = hsv[:, 0] * 2 * np.pi
    w = hsv[:, 1]
    f["hue_cos"] = float((np.cos(hh) * w).sum() / (w.sum() + 1e-9))
    f["hue_sin"] = float((np.sin(hh) * w).sum() / (w.sum() + 1e-9))

    # ---- текстура: градиент яркости внутри листа (жилкование), дисперсия лапласиана
    gray = color.rgb2gray(rgb)
    gm = filters.sobel(filters.gaussian(gray, 1))
    f["grad_mean"] = float(gm[inner].mean())
    lap = cv2.Laplacian((gray * 255).astype(np.uint8), cv2.CV_64F)
    f["lap_var"] = float(np.log10(lap[inner].var() + 1e-6))
    return f
