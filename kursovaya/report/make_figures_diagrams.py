import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
O="figures/"

def box(ax,x,y,w,h,text,fc="#E8EEF7",fs=9):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.02,rounding_size=0.08",fc=fc,ec="#2b3a55",lw=1))
    ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=fs)
def arrow(ax,x1,y1,x2,y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",mutation_scale=12,lw=1.1,color="#2b3a55"))

# --- архитектура LeNet-S
fig,ax=plt.subplots(figsize=(11,3.3)); ax.set_xlim(0,22); ax.set_ylim(0,6.6); ax.axis("off")
items=[("Вход\n28×28×1","#F3F3F3"),("Conv 5×5\n6 фильтров\nsame + ReLU\n28×28×6","#DCE6F5"),("MaxPool 2×2\n14×14×6","#F6E3C8"),
       ("Conv 5×5\n16 фильтров\nvalid + ReLU\n10×10×16","#DCE6F5"),("MaxPool 2×2\n5×5×16","#F6E3C8"),("Flatten\n400","#F3F3F3"),
       ("Dense 84\nReLU\nDropout 0,3","#E3F1DF"),("Dense 10\nsoftmax","#E3F1DF")]
w=2.2; g=0.35; x=0.2
for i,(t,c) in enumerate(items):
    box(ax,x,1.6,w,3.4,t,c,fs=9)
    if i<len(items)-1: arrow(ax,x+w,3.3,x+w+g,3.3)
    x+=w+g
pars=[(1,"156"),(3,"2 416"),(6,"33 684"),(7,"850")]
for i,p in pars: ax.text(0.2+i*(w+g)+w/2,0.9,f"{p} парам.",ha="center",fontsize=9,color="#444")
ax.text(11,6.1,"Всего обучаемых параметров: 37 106",ha="center",fontsize=10,weight="bold")
plt.savefig(O+"fig_arch.png",dpi=170,bbox_inches="tight"); plt.close()

# --- конвейер распознавания
fig,ax=plt.subplots(figsize=(11,5.2)); ax.set_xlim(0,22); ax.set_ylim(0,10.5); ax.axis("off")
row1=["Изображение\n(файл или холст)","Градации серого,\nопределение\nполярности","Оценка фона\n(плоскость),\nвычитание","Порог по шуму,\nбинаризация\n(0,25 от пика)"]
row2=["Компоненты\nсвязности,\nудаление мелких","Рамка вокруг\nцифры, масштаб\nдо 20×20","Центрирование\nпо центру масс\nв 28×28","Нейронная сеть\nLeNet-S,\nsoftmax"]
w=4.6;g=0.9
for r,(row,y) in enumerate([(row1,6.0),(row2,1.5)]):
    for i,t in enumerate(row):
        x=0.3+i*(w+g)
        box(ax,x,y,w,3.0,t,"#DCE6F5" if not(r==1 and i==3) else "#E3F1DF",fs=10)
        if i<3: arrow(ax,x+w,y+1.5,x+w+g,y+1.5)
arrow(ax,0.3+3*(w+g)+w/2,6.0,0.3+w/2,4.5+0.0) if False else None
ax.add_patch(FancyArrowPatch((0.3+3*(w+g)+w/2,6.0),(0.3+w/2,4.5),connectionstyle="arc3,rad=0",arrowstyle="-|>",mutation_scale=12,lw=1.1,color="#2b3a55",linestyle="--"))
ax.text(11,5.25,"",ha="center")
ax.text(21.6,0.3,"Результат: цифра и вероятности классов",ha="right",fontsize=10,style="italic")
plt.savefig(O+"fig_pipeline.png",dpi=170,bbox_inches="tight"); plt.close()
