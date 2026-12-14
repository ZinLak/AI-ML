"""Подготовка набора Folio для отправки: уменьшает фотографии листьев и упаковывает в небольшой zip.

Использование:
    python prepare_folio.py <папка_с_распакованным_Folio> [folio_small.zip]

Папка должна содержать подпапки по видам растений (одна подпапка = один вид, внутри ~20 фотографий).
Структура вложенности не важна: скрипт обходит все подпапки, а название вида берёт из имени
папки, в которой лежит фотография. Нужна только библиотека Pillow:  pip install pillow
"""
import sys
import zipfile
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps

MAX_SIDE = 512                      # длинная сторона уменьшенного изображения, px
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("folio_small.zip")
    files = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not files:
        sys.exit(f"В папке {src} не найдено изображений")

    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as zf:
        for path in files:
            with Image.open(path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")      # учитываем поворот из EXIF
                im.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
                buf = BytesIO()
                im.save(buf, "JPEG", quality=92)
            name = f"{path.parent.name}/{path.stem}.jpg"
            zf.writestr(name, buf.getvalue())
            n += 1
    species = {p.parent.name for p in files}
    print(f"Готово: {n} изображений, {len(species)} папок (видов) -> {out} ({out.stat().st_size / 1e6:.1f} МБ)")


if __name__ == "__main__":
    main()
