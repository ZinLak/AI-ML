"""Модели Keras: классический LeNet-5, упрощённые аналоги и MLP для сравнения.

LeNet-5 (LeCun et al., 1998): вход 32x32 -> C1 (6 фильтров 5x5) -> S2 (подвыборка 2x2) ->
C3 (16 фильтров 5x5) -> S4 (подвыборка 2x2) -> C5 (120) -> F6 (84) -> выход (10).
Здесь «классический» вариант воспроизведён средствами Keras: вход 28x28 дополняется нулями до 32x32,
активация tanh, средняя подвыборка, слои C3 полносвязные по каналам (в оригинале – частичная схема).

Упрощённый аналог (LeNet-S): вход 28x28 принимается без дополнения (padding="same" в C1),
слой C5 (120 нейронов) удалён, активация ReLU, подвыборка по максимуму (варианты задаются параметрами).
"""
import keras
from keras import layers


def _act(name):
    return layers.Activation(name)


def _pool(name):
    return layers.AveragePooling2D(2) if name == "avg" else layers.MaxPooling2D(2)


def build_model(spec):
    """spec: dict с ключами arch ('mlp' | 'lenet5' | 'lenet_s'), act, pool, dropout, opt, lr, batch."""
    arch = spec["arch"]
    inp = keras.Input(shape=(28, 28, 1))
    if arch == "mlp":
        x = layers.Flatten()(inp)
        x = layers.Dense(128, activation="relu")(x)
    elif arch == "lenet5":
        x = layers.ZeroPadding2D(2)(inp)                              # 28x28 -> 32x32
        x = layers.Conv2D(6, 5, activation="tanh")(x)                 # C1: 28x28x6
        x = layers.AveragePooling2D(2)(x)                             # S2: 14x14x6
        x = layers.Conv2D(16, 5, activation="tanh")(x)                # C3: 10x10x16
        x = layers.AveragePooling2D(2)(x)                             # S4: 5x5x16
        x = layers.Flatten()(x)
        x = layers.Dense(120, activation="tanh")(x)                   # C5
        x = layers.Dense(84, activation="tanh")(x)                    # F6
    elif arch == "lenet_s":
        act, pool = spec.get("act", "relu"), spec.get("pool", "max")
        x = layers.Conv2D(6, 5, padding="same")(inp)                  # 28x28x6
        x = _act(act)(x)
        x = _pool(pool)(x)                                            # 14x14x6
        x = layers.Conv2D(16, 5)(x)                                   # 10x10x16
        x = _act(act)(x)
        x = _pool(pool)(x)                                            # 5x5x16
        x = layers.Flatten()(x)
        x = layers.Dense(84)(x)
        x = _act(act)(x)
        if spec.get("dropout", 0) > 0:
            x = layers.Dropout(spec["dropout"])(x)
    else:
        raise ValueError(arch)
    out = layers.Dense(10, activation="softmax")(x)
    model = keras.Model(inp, out, name=spec.get("name", arch))
    lr = spec.get("lr", 1e-3)
    opt = spec.get("opt", "adam")
    if opt == "adam":
        o = keras.optimizers.Adam(learning_rate=lr)
    elif opt == "rmsprop":
        o = keras.optimizers.RMSprop(learning_rate=lr)
    elif opt == "sgd":
        o = keras.optimizers.SGD(learning_rate=lr, momentum=spec.get("momentum", 0.9))
    else:
        raise ValueError(opt)
    model.compile(optimizer=o, loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
