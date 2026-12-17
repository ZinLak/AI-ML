"""Программа с окном для рисования цифры мышью и мгновенным распознаванием (tkinter + Pillow).

Запуск:  python app.py [--model model/mnist_lenet_s.keras]
Рисуйте цифру левой кнопкой мыши; результат обновляется после каждого штриха. Кнопка «Очистить»
стирает холст. Для работы нужен установленный модуль tkinter (входит в стандартную поставку Python
для Windows и macOS; в Linux: sudo apt install python3-tk). В Google Colab окно открыть нельзя.
"""
import argparse
import tkinter as tk

import numpy as np
from PIL import Image, ImageDraw

from recognize import DEFAULT_MODEL, Recognizer

CANVAS = 280
BRUSH = 18


class App:
    def __init__(self, root, recognizer):
        self.rec = recognizer
        root.title("Распознавание рукописных цифр (LeNet-5, MNIST)")
        self.canvas = tk.Canvas(root, width=CANVAS, height=CANVAS, bg="white", cursor="pencil",
                                highlightthickness=1, highlightbackground="gray")
        self.canvas.grid(row=0, column=0, rowspan=3, padx=10, pady=10)
        self.digit_var = tk.StringVar(value="–")
        self.conf_var = tk.StringVar(value="Нарисуйте цифру")
        tk.Label(root, textvariable=self.digit_var, font=("Arial", 72, "bold"), width=2).grid(row=0, column=1, padx=10)
        tk.Label(root, textvariable=self.conf_var, font=("Arial", 11)).grid(row=1, column=1, padx=10)
        self.bars = tk.Canvas(root, width=260, height=190, bg="white", highlightthickness=0)
        self.bars.grid(row=0, column=2, rowspan=2, padx=10, pady=10)
        tk.Button(root, text="Очистить", width=14, command=self.clear).grid(row=2, column=1, columnspan=2, pady=10)
        self.img = Image.new("L", (CANVAS, CANVAS), 255)      # копия рисунка для распознавания
        self.draw = ImageDraw.Draw(self.img)
        self.last = None
        self.canvas.bind("<Button-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_move)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.show_probs(np.zeros(10))

    def _stroke(self, x, y):
        r = BRUSH / 2
        if self.last is not None:
            self.canvas.create_line(*self.last, x, y, width=BRUSH, fill="black", capstyle=tk.ROUND, smooth=True)
            self.draw.line([*self.last, x, y], fill=0, width=BRUSH)
        self.canvas.create_oval(x - r, y - r, x + r, y + r, fill="black", outline="black")
        self.draw.ellipse([x - r, y - r, x + r, y + r], fill=0)
        self.last = (x, y)

    def on_press(self, e):
        self.last = None
        self._stroke(e.x, e.y)

    def on_move(self, e):
        self._stroke(e.x, e.y)

    def on_release(self, e):
        self.last = None
        self.recognize()

    def recognize(self):
        res = self.rec.predict(self.img, invert=True)
        if res["digit"] is None:
            self.digit_var.set("–")
            self.conf_var.set("Цифра не найдена")
            self.show_probs(np.zeros(10))
            return
        self.digit_var.set(str(res["digit"]))
        self.conf_var.set(f"уверенность {res['confidence']:.0%}")
        self.show_probs(res["probs"], res["digit"])

    def show_probs(self, p, best=None):
        self.bars.delete("all")
        for i in range(10):
            y = 4 + i * 18
            w = int(200 * float(p[i]))
            self.bars.create_text(8, y + 7, text=str(i), font=("Arial", 9))
            self.bars.create_rectangle(20, y, 20 + max(w, 1), y + 14, fill="#2a7fff" if i == best else "#b0b0b0", outline="")
            self.bars.create_text(228, y + 7, text=f"{float(p[i]):.2f}", font=("Arial", 8))

    def clear(self):
        self.canvas.delete("all")
        self.draw.rectangle([0, 0, CANVAS, CANVAS], fill=255)
        self.digit_var.set("–")
        self.conf_var.set("Нарисуйте цифру")
        self.show_probs(np.zeros(10))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    args = ap.parse_args()
    rec = Recognizer(args.model)
    root = tk.Tk()
    App(root, rec)
    root.mainloop()


if __name__ == "__main__":
    main()
