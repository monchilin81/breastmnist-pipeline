"""Ampliación: repartir de nuevo entrenamiento, validación y test (petición de la defensa del 10 dic:
«semillas que cambien también validación y test»).

Las semillas del proyecto cambian la inicialización y el orden de los lotes, pero la partición es siempre
la oficial de MedMNIST. Aquí se juntan las 780 imágenes y se reparten otra vez, con los mismos tamaños
(546 / 78 / 156) y la misma proporción de malignas, de dos maneras:

- «aleatoria»: cada imagen por separado (como la oficial).
- «agrupada»: las casi gemelas (distancia euclídea por debajo del valle del histograma, el mismo criterio que la
  auditoría del Bloque 4) van siempre a la misma partición. Es lo más parecido a partir por paciente que
  permite un conjunto sin identificador de paciente.

En las dos se usa el mismo procedimiento (`StratifiedGroupKFold`): en la aleatoria cada imagen es su propio grupo.
"""
import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.metrics import pairwise_distances
from sklearn.model_selection import StratifiedGroupKFold



def distancias(X01):
    """Matriz de distancias euclídeas entre las imágenes (28 px en [0, 1]), con la diagonal a infinito."""
    P = X01.reshape(len(X01), -1)
    d = pairwise_distances(P)
    np.fill_diagonal(d, np.inf)
    return d


def grupos_casi_gemelas(X01, umbral):
    """Componentes conexas del grafo «casi gemela de»: dos imágenes están unidas si su distancia es menor que
    `umbral` (el del Bloque 4 y el Bloque 6: valle del histograma de distancias de train a train, 1,62).
    Devuelve el número de grupo de cada imagen."""
    d = distancias(X01)
    _, grupos = connected_components(d < umbral, directed=False)
    return grupos


def repartir(y, grupos, semilla):
    """Índices (train, val, test) con 156 de test (1/5) y 78 de validación (1/8 del resto), estratificados por
    clase y sin partir ningún grupo."""
    idx = np.arange(len(y))
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semilla)
    resto, test = next(sgkf.split(idx, y, grupos))
    sgkf2 = StratifiedGroupKFold(n_splits=8, shuffle=True, random_state=semilla)
    tr, va = next(sgkf2.split(resto, y[resto], grupos[resto]))
    return resto[tr], resto[va], test


def fraccion_con_gemela(X01, consulta, base, umbral):
    """Fracción de imágenes de `consulta` con una casi gemela en `base`."""
    P = X01.reshape(len(X01), -1)
    d = pairwise_distances(P[consulta], P[base]).min(1)
    return float(np.mean(d < umbral))
