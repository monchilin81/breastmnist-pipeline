"""Bloque 1: realce de contraste, ruido, filtros, PSNR y filtrado en frecuencia.

Los parámetros espaciales están pensados para la rejilla de 28 × 28 px de BreastMNIST
(los valores de los cuadernos de clase eran para 256 px; se reducen en proporción).
"""
import json

import cv2
import numpy as np
import pandas as pd
from skimage import util
from skimage.metrics import peak_signal_noise_ratio
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------- Contraste
def aplicar_clahe(img_u8, clip=2.0, tiles=(3, 3)):
    """CLAHE de OpenCV. Con tiles 3×3 cada parche mide ≈ 9 px en una imagen de 28 px."""
    return cv2.createCLAHE(clipLimit=clip, tileGridSize=tiles).apply(img_u8)


def clahe_lote(X_u8, clip=2.0, tiles=(3, 3)):
    return np.stack([aplicar_clahe(im, clip, tiles) for im in X_u8])


# --------------------------------------------------------------------- Ruido
# Mismos niveles que en la práctica 1.
RUIDOS = {
    "gaussiano": dict(mode="gaussian", var=0.01),
    "sal_pimienta": dict(mode="s&p", amount=0.05),
    "speckle": dict(mode="speckle", var=0.05),
}


def anadir_ruido(img_u8, tipo, semilla):
    """Devuelve la imagen con ruido, en uint8 (se recorta a [0, 1] antes de convertir)."""
    ruidosa = util.random_noise(util.img_as_float(img_u8), rng=semilla, **RUIDOS[tipo])
    return util.img_as_ubyte(np.clip(ruidosa, 0, 1))


# ------------------------------------------------------------------- Filtros
# Kernels de 3×3: en 28 px un 5×5 ya abarca casi la quinta parte del ancho.
FILTROS = {
    "media": lambda im: cv2.blur(im, (3, 3)),
    "gaussiano": lambda im: cv2.GaussianBlur(im, (3, 3), 0.8),
    "mediana": lambda im: cv2.medianBlur(im, 3),
}


def filtrar_lote(X_u8, nombre):
    if nombre in (None, "ninguno"):
        return X_u8.copy()
    return np.stack([FILTROS[nombre](im) for im in X_u8])


def psnr(ref_u8, img_u8):
    return peak_signal_noise_ratio(ref_u8, img_u8, data_range=255)


def tabla_psnr(X_u8, semillas=(0, 1, 2)):
    """PSNR (dB) frente a la imagen de referencia, para cada imagen, ruido, filtro y semilla.
    Incluye la fila «sin_ruido» (filtrar una imagen limpia) y la columna «sin_filtrar»."""
    filas = []
    for i, ref in enumerate(X_u8):
        for nombre, fn in FILTROS.items():           # sin ruido: no depende de la semilla
            filas.append(dict(imagen=i, semilla=-1, ruido="sin_ruido", filtro=nombre, psnr=psnr(ref, fn(ref))))
        for s in semillas:
            for tipo in RUIDOS:
                r = anadir_ruido(ref, tipo, semilla=s * 100_000 + i)   # semilla distinta por imagen
                filas.append(dict(imagen=i, semilla=s, ruido=tipo, filtro="sin_filtrar", psnr=psnr(ref, r)))
                for nombre, fn in FILTROS.items():
                    filas.append(dict(imagen=i, semilla=s, ruido=tipo, filtro=nombre, psnr=psnr(ref, fn(r))))
    return pd.DataFrame(filas)


def resumir_psnr(df):
    """Media ± desviación entre semillas (primero se promedia sobre las imágenes de cada semilla)."""
    por_semilla = df.groupby(["ruido", "filtro", "semilla"])["psnr"].mean().reset_index()
    r = por_semilla.groupby(["ruido", "filtro"])["psnr"].agg(["mean", "std"]).fillna(0.0)
    return r


# ---------------------------------------------------------------- Frecuencia
def espectro(img):
    """Espectro centrado y su magnitud en escala logarítmica (para verlo)."""
    F = np.fft.fftshift(np.fft.fft2(img))
    return F, np.log1p(np.abs(F))


def mascara_paso_bajo(shape, radio):
    h, w = shape
    y, x = np.ogrid[:h, :w]
    return (np.hypot(x - w // 2, y - h // 2) <= radio).astype(float)


def paso_bajo_ideal(img_f, radio):
    F, _ = espectro(img_f)
    return np.real(np.fft.ifft2(np.fft.ifftshift(F * mascara_paso_bajo(img_f.shape, radio))))


def sigma_espacial_equivalente(radio, n):
    """Gaussiano espacial «equivalente» a un paso bajo de radio D0 (en muestras de frecuencia):
    se toma σ_f = D0 y, como la transformada de una gaussiana de σ_s es otra gaussiana
    de σ_f = N / (2π σ_s), queda σ_s = N / (2π D0)."""
    return n / (2 * np.pi * radio)


def gaussiano_espacial(img_f, sigma):
    return cv2.GaussianBlur(img_f, (0, 0), sigmaX=sigma, borderType=cv2.BORDER_REFLECT)


def tabla_frecuencia(X_u8, radios, semillas=(0, 1, 2), ruidos=("gaussiano", "sal_pimienta", "speckle")):
    """PSNR del paso bajo ideal frente al gaussiano espacial equivalente, con cada radio."""
    filas = []
    n = X_u8.shape[-1]
    for i, ref in enumerate(X_u8):
        for s in semillas:
            for tipo in ruidos:
                r = util.img_as_float(anadir_ruido(ref, tipo, semilla=s * 100_000 + i))
                for D0 in radios:
                    sig = sigma_espacial_equivalente(D0, n)
                    pb = util.img_as_ubyte(np.clip(paso_bajo_ideal(r, D0), 0, 1))
                    ga = util.img_as_ubyte(np.clip(gaussiano_espacial(r, sig), 0, 1))
                    filas.append(dict(imagen=i, semilla=s, ruido=tipo, radio=D0, sigma=sig,
                                      psnr_paso_bajo=psnr(ref, pb), psnr_gaussiano=psnr(ref, ga)))
    return pd.DataFrame(filas)


# ------------------------------------------------- Decidir con un clasificador
def f1_cv(X_u8, y, semillas=(0, 1, 2), pliegues=3, n_pca=50):
    """F1 macro con validación cruzada estratificada (solo train), con un clasificador
    sencillo y fijo: escalado → PCA(50) → regresión logística. Devuelve una lista con
    un valor por pliegue y semilla (3 × 3 = 9)."""
    Xf = X_u8.reshape(len(X_u8), -1).astype(np.float32) / 255.0
    res = []
    for s in semillas:
        cv = StratifiedKFold(n_splits=pliegues, shuffle=True, random_state=s)
        for tr, te in cv.split(Xf, y):
            modelo = make_pipeline(StandardScaler(), PCA(n_components=n_pca, random_state=s),
                                   LogisticRegression(max_iter=5000))
            modelo.fit(Xf[tr], y[tr])
            res.append(f1_score(y[te], modelo.predict(Xf[te]), average="macro"))
    return res


def separacion_clases(X_u8, y):
    """Cuánto se parecen las intensidades de las dos clases.
    - solape: intersección de los histogramas normalizados de píxeles (1 = idénticos, 0 = disjuntos).
    - dif_medias: nivel de gris medio de normal/benigno menos el de maligno (0–255)."""
    f = X_u8.reshape(len(X_u8), -1)
    h1 = np.histogram(f[y == 1], 256, (0, 256))[0] / f[y == 1].size
    h0 = np.histogram(f[y == 0], 256, (0, 256))[0] / f[y == 0].size
    return {"solape": float(np.minimum(h1, h0).sum()),
            "dif_medias": float(f[y == 0].mean() - f[y == 1].mean())}


def ruido_estimado(X_u8):
    """σ del ruido de cada imagen en niveles de gris (estimador robusto de Donoho con wavelets,
    `skimage.restoration.estimate_sigma`)."""
    from skimage.restoration import estimate_sigma
    return np.array([estimate_sigma(im / 255.0) * 255 for im in X_u8])


def mejora_clara(f1_con, f1_sin):
    """Regla de decisión (declarada en la memoria): se adopta el cambio solo si la media
    con él supera a la media sin él en más de una desviación típica de la referencia."""
    return float(np.mean(f1_con)) > float(np.mean(f1_sin)) + float(np.std(f1_sin))


# ---------------------------------------------------- Aplicar las decisiones
def preprocesar(X_u8, decisiones):
    """Aplica el preprocesado fijado en el B1 (lo usan los bloques siguientes).
    Devuelve float32 en [0, 1]; la estandarización con la media y la desviación de train
    se hace después, en cada modelo."""
    X = X_u8
    if decisiones.get("clahe"):
        X = clahe_lote(X, decisiones["clahe_clip"], tuple(decisiones["clahe_tiles"]))
    X = filtrar_lote(X, decisiones.get("filtro", "ninguno"))
    return X.astype(np.float32) / 255.0


def cargar_decisiones(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)
