"""Carga de BreastMNIST para todo el proyecto.

Etiquetas: en MedMNIST, 0 = maligno y 1 = normal/benigno. El enunciado pide que la
clase positiva sea la patológica (grupos 1 y 4), así que aquí se invierten:
    y = 1 - y_medmnist   ->   1 = maligno (positiva), 0 = normal/benigno.
"""
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
NOMBRES_CLASE = {0: "normal/benigno", 1: "maligno"}


def raiz_proyecto():
    """Carpeta raíz del repositorio (la que contiene utils/utils_proyecto.py),
    para que las rutas sean relativas se ejecute el cuaderno desde donde se ejecute."""
    p = Path.cwd().resolve()
    for d in [p, *p.parents]:
        if (d / "utils" / "utils_proyecto.py").is_file():
            return d
    raise FileNotFoundError("No encuentro la raíz del proyecto (utils/utils_proyecto.py)")


def cargar_split(split, size=28):
    """Devuelve (X, y): X uint8 de forma (N, size, size) e y con 1 = maligno."""
    from medmnist import BreastMNIST
    ds = BreastMNIST(split=split, download=True, size=size)
    X = np.asarray(ds.imgs, dtype=np.uint8)
    y = 1 - np.asarray(ds.labels).ravel().astype(int)
    return X, y


def cargar_todo(size=28):
    """Diccionario {split: (X, y)} con las tres particiones oficiales."""
    return {s: cargar_split(s, size) for s in SPLITS}
