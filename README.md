# Системы искусственного интеллекта: лабораторные работы

Вариант: **22**.

| Работа | Тема | Вариант | Содержимое |
|---|---|---|---|
| [ЛР 1](lab01) | Анализ данных «Титаника» (pandas) | общее задание | `Lab01.ipynb`, `titanic_train.csv`, `Отчет_ЛР1.docx` |
| [ЛР 2](lab02) | Pandas и основы Python | 22 − 20 = 2: `y = cos(x1 + x2)` | `lab02.py`, `data.csv`, `data_filtered.csv`, рисунки, `Отчет_ЛР2.docx` |
| [ЛР 3](lab03) | Линейная регрессия | 22: Combined Cycle Power Plant | `lab03.py`, `CCPP.csv`, `results/`, `Отчет_ЛР3.docx` |
| [ЛР 4](lab04) | Основы нейронных сетей (Perceptron, MLPClassifier) | 22: Indoor User Movement Prediction from RSS data | `lab04.py`, `data/`, `features.csv`, `results/`, `Отчет_ЛР4.docx` |
| [ЛР 5](lab05) | Кластеризация (KMeans, Ward, GMM, DBSCAN, Spectral, AffinityPropagation) | 22: Folio (листья 32 видов растений) | `lab05.py`, `leaf_features.py`, `data/images/`, `features.csv`, `results/`, `Отчет_ЛР5.docx` |
| [ЛР 6](lab06) | Свёрточные сети (Keras) | Fashion-MNIST (выбран самостоятельно: в задании список вариантов отсутствует) | `train.py`, `check.py`, `common.py`, `model/fashion_cnn.keras`, `results/`, `Отчет_ЛР6.docx` |
| [Курсовая работа](kursovaya) | Система распознавания рукописных цифр: упрощённый аналог LeNet-5 на MNIST (тема №31) | тема 31 | `experiments.py`, `preprocess.py`, `models.py`, `recognize.py`, `app.py`, `tests/`, `results/`, `model/`, `Курсовая_работа_Фокин.docx` |

## Запуск

```bash
pip install -r requirements.txt

jupyter notebook lab01/Lab01.ipynb      # ЛР 1 (блокнот уже выполнен, выводы сохранены)
python lab02/lab02.py                   # ЛР 2; --no-show — без открытия окон
python lab03/lab03.py                   # ЛР 3; --no-show — без открытия окон (≈3 мин, в основном Lasso)
python lab04/lab04.py                   # ЛР 4 (≈2–3 мин); рисунки и таблицы – в lab04/results/
python lab05/lab05.py                   # ЛР 5 (≈1–2 мин); --rebuild — заново извлечь признаки из изображений
python lab06/train.py                   # ЛР 6 (нужен tensorflow, лучше с GPU); проверка: python lab06/check.py --test
python kursovaya/experiments.py         # курсовая (нужен tensorflow); тесты: python -m unittest discover -s kursovaya/tests
```

Скрипты ЛР 2 и ЛР 3 сохраняют рисунки и таблицы рядом с собой (ЛР 3 – в `lab03/results/`).

## Источники данных

- `titanic_train.csv` – из репозитория курса <https://github.com/ulstu/ml>.
- `CCPP.csv` – набор Combined Cycle Power Plant (UCI, DOI 10.24432/C5002N), CSV-представление файла `Folds5x2_pp.xlsx`
  (9568 строк, столбцы AT, V, AP, RH, PE).
- `lab04/data/MovementAAL/` – набор Indoor User Movement Prediction from RSS data (UCI, DOI 10.24432/C5761H): 314 последовательностей RSS,
  метки классов и группировка по окружениям. При использовании необходимо ссылаться на: D. Bacciu et al., Neural Computing and Applications, 24(6), 1451–1464, 2014 (см. `lab04/data/MovementAAL/README.txt`).
- `lab05/data/images/` – набор Folio (UCI, DOI 10.24432/C5TW3F, лицензия CC BY 4.0): 637 фотографий листьев 32 видов, уменьшенных
  до 512 пикселей по длинной стороне скриптом `lab05/prepare_folio.py` (исходный архив скачивается с сайта UCI).
  При использовании необходимо ссылаться на: T. Munisami, M. Ramsurn, S. Kishnah, S. Pudaruth, Procedia Computer Science, 58, 740–747, 2015.
- ЛР 6: Fashion-MNIST загружается автоматически функцией `keras.datasets.fashion_mnist.load_data()` (Xiao, Rasul, Vollgraf, arXiv:1708.07747, лицензия MIT).
- Курсовая работа: MNIST загружается функцией `keras.datasets.mnist.load_data()` (LeCun, Cortes, Burges, <https://yann.lecun.com/exdb/mnist>).
