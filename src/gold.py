"""Bloque 3: las 15 imágenes gold (las anotan a mano los tres miembros, por separado).

Se eligen 15 de las 21 imágenes malignas de validación, al azar con semilla 0, y se
amplían a 128 × 128 px para poder anotarlas (en 28 px no se puede dibujar un contorno).
Las gold nunca entran en entrenamiento: solo sirven para evaluar.
"""
import cv2
import numpy as np
import pandas as pd

TAM = 128
N_GOLD = 15


def indices_gold(y_val, n=N_GOLD, semilla=0):
    """Índices (en la partición val) de las imágenes gold, ordenados."""
    malignas = np.where(y_val == 1)[0]
    return np.sort(np.random.default_rng(semilla).choice(malignas, n, replace=False))


def ampliar(img_u8, tam=TAM):
    """28 → 128 px con interpolación bicúbica (la misma para anotar y para segmentar)."""
    return cv2.resize(img_u8, (tam, tam), interpolation=cv2.INTER_CUBIC)


def exportar(X_val, y_val, carpeta):
    """Guarda gold_01.png … gold_15.png (128 px, gris) y la tabla gold → índice de val."""
    carpeta.mkdir(parents=True, exist_ok=True)
    filas = []
    for k, i in enumerate(indices_gold(y_val), start=1):
        nombre = f"gold_{k:02d}"
        cv2.imwrite(str(carpeta / f"{nombre}.png"), ampliar(X_val[i]))
        filas.append({"gold": nombre, "indice_val": int(i)})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(carpeta / "indices_gold.csv", index=False)
    return tabla
