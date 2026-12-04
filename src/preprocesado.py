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
    """CLAHE de OpenCV. En una imagen de 28 px, tiles 2×2 → parches de 14×14 px, 4×4 → 7×7 y
    3×3 → 10×10 (OpenCV rellena la imagen hasta 30 px para que la división sea exacta).

    Ojo con el clip: OpenCV lo convierte en un tope de cuentas por nivel de gris,
    max(1, int(clip · píxeles del parche / 256)). En parches tan pequeños, con clips bajos el
    tope vale 1 y la imagen sale idéntica (comprobado con las 546 imágenes de train):
    con 4×4 dan lo mismo los clips 1, 2, 4 y 8; con 3×3, los clips 1, 2 y 4; con 2×2, solo 1 y 2."""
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


def tabla_psnr(X_u8, semillas=(0, 1, 2), filtros=None):
    """PSNR (dB) frente a la imagen de referencia, para cada imagen, ruido, filtro y semilla.
    Incluye la fila «sin_ruido» (filtrar una imagen limpia) y la columna «sin_filtrar».
    `filtros` (nombre → función) es por defecto FILTROS, los tres de 3×3 del apartado 1.3."""
    filtros = FILTROS if filtros is None else filtros
    filas = []
    for i, ref in enumerate(X_u8):
        for nombre, fn in filtros.items():           # sin ruido: no depende de la semilla
            filas.append(dict(imagen=i, semilla=-1, ruido="sin_ruido", filtro=nombre, psnr=psnr(ref, fn(ref))))
        for s in semillas:
            for tipo in RUIDOS:
                r = anadir_ruido(ref, tipo, semilla=s * 100_000 + i)   # semilla distinta por imagen
                filas.append(dict(imagen=i, semilla=s, ruido=tipo, filtro="sin_filtrar", psnr=psnr(ref, r)))
                for nombre, fn in filtros.items():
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


def espectro_hann(img):
    """Como `espectro`, pero multiplicando antes la imagen por una ventana de Hann 2D (vale 1 en
    el centro y baja suavemente a 0 en los bordes). La DFT trata la imagen como si se repitiera
    periódicamente; con la ventana, los bordes opuestos ya no forman un salto al unirse."""
    h, w = img.shape
    return espectro(img * np.outer(np.hanning(h), np.hanning(w)))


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


# ------------------------------------------- Comprobaciones de las decisiones
SIGMAS_BARRIDO = (0.5, 0.8, 1.0, 1.2, 1.5)


def filtros_barrido(kernels=(3, 5), sigmas=SIGMAS_BARRIDO):
    """Filtros del barrido del apartado 1.3: gaussiano de cada kernel con cada σ, más la media y
    la mediana de 5×5. Devuelve {nombre: (kernel, σ, función)}; σ = NaN si el filtro no tiene."""
    conf = {}
    for k in kernels:
        for s in sigmas:
            conf[f"gaussiano {k}×{k}, σ {s}"] = (k, s, (lambda k, s: lambda im: cv2.GaussianBlur(im, (k, k), s))(k, s))
    conf["media 5×5"] = (5, np.nan, lambda im: cv2.blur(im, (5, 5)))
    conf["mediana 5×5"] = (5, np.nan, lambda im: cv2.medianBlur(im, 5))
    return conf


def barrido_kernel(X_ref_u8, X_tr_u8, y_tr, semillas=(0, 1, 2), kernels=(3, 5), sigmas=SIGMAS_BARRIDO):
    """Barrido del tamaño de kernel y de σ de los filtros del apartado 1.3.

    - PSNR: mismas imágenes de referencia, ruidos (RUIDOS) y semillas (s · 100 000 + i) que la
      tabla del 1.3 (`tabla_psnr` + `resumir_psnr`, desviación entre semillas igual que allí).
    - F1 macro: `f1_cv` en train (3 pliegues × 3 semillas), desviación con ddof = 0 como en el
      resto del cuaderno. La primera fila («ninguno») es la referencia sin filtrar.
    Devuelve (tabla_psnr, tabla_f1)."""
    conf = filtros_barrido(kernels, sigmas)
    res = resumir_psnr(tabla_psnr(X_ref_u8, semillas, {n: fn for n, (_, _, fn) in conf.items()}))
    res = res.drop(index="sin_filtrar", level="filtro").reset_index()
    res["kernel"] = res["filtro"].map(lambda n: conf[n][0])
    res["sigma"] = res["filtro"].map(lambda n: conf[n][1])
    res["orden"] = res["filtro"].map(list(conf).index)
    t_psnr = (res.rename(columns={"mean": "psnr_media", "std": "psnr_desv"})
                 .sort_values(["ruido", "orden"])[["ruido", "filtro", "kernel", "sigma", "psnr_media", "psnr_desv"]]
                 .reset_index(drop=True))

    f1_ref = f1_cv(X_tr_u8, y_tr, semillas)
    filas = [dict(filtro="ninguno", kernel=np.nan, sigma=np.nan, f1_media=np.mean(f1_ref), f1_desv=np.std(f1_ref))]
    for nombre, (k, s, fn) in conf.items():
        f1 = f1_cv(np.stack([fn(im) for im in X_tr_u8]), y_tr, semillas)
        filas.append(dict(filtro=nombre, kernel=k, sigma=s, f1_media=np.mean(f1), f1_desv=np.std(f1)))
    t_f1 = pd.DataFrame(filas).rename(columns={"f1_media": "F1 macro (media)", "f1_desv": "F1 macro (desv.)"})
    return t_psnr, t_f1


def normalizar_por_imagen(X):
    """Cada imagen con su propia media y desviación (la alternativa a la normalización global)."""
    X = X.astype(np.float32)
    return (X - X.mean(axis=(1, 2), keepdims=True)) / (X.std(axis=(1, 2), keepdims=True) + 1e-6)


def diagnostico_normalizacion(datos, semillas=(0, 1, 2)):
    """Diagnóstico para decidir la normalización: tipo y rango, saturación (píxeles a 0 y a 255),
    media y desviación por partición, variación del brillo medio entre imágenes (y por clase) y
    contraste por imagen. Además compara, solo con train y con `f1_cv`, la normalización global
    (la del B1) con la normalización por imagen.

    `datos` = {partición: (X uint8, y)}, como lo devuelve `cargar_todo`.
    Devuelve (tabla por partición, dict con las F1 de train: 'global' y 'por_imagen')."""
    filas = []
    for s, (X, y) in datos.items():
        f = X.reshape(len(X), -1)
        m, d = f.mean(1), f.std(1)                 # brillo medio y contraste de cada imagen
        filas.append({
            "partición": s, "n": len(X), "dtype": str(X.dtype), "mín": int(X.min()), "máx": int(X.max()),
            "media_global": round(float(X.mean()), 1), "desv_global": round(float(X.std()), 1),
            "pix_total": int(X.size), "pix_a_0": int((X == 0).sum()), "pix_a_255": int((X == 255).sum()),
            "pct_pix_0": round(100 * float((X == 0).mean()), 2), "pct_pix_255": round(100 * float((X == 255).mean()), 2),
            "pct_img_con_0": round(100 * float((f == 0).any(1).mean()), 1),
            "brillo_img_min": round(float(m.min()), 1), "brillo_img_p5": round(float(np.percentile(m, 5)), 1),
            "brillo_img_mediana": round(float(np.median(m)), 1), "brillo_img_p95": round(float(np.percentile(m, 95)), 1),
            "brillo_img_max": round(float(m.max()), 1),
            "brillo_img_mediana_maligno": round(float(np.median(m[y == 1])), 1),
            "brillo_img_mediana_benigno": round(float(np.median(m[y == 0])), 1),
            "contraste_img_p5": round(float(np.percentile(d, 5)), 1), "contraste_img_p95": round(float(np.percentile(d, 95)), 1),
        })
    Xtr, ytr = datos["train"]
    f1 = {"global": f1_cv(Xtr, ytr, semillas),
          # f1_cv divide entre 255 y después estandariza cada píxel; se multiplica por 255 para que
          # la entrada sea exactamente la imagen normalizada por imagen
          "por_imagen": f1_cv(normalizar_por_imagen(Xtr) * 255.0, ytr, semillas)}
    return pd.DataFrame(filas).set_index("partición"), f1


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
