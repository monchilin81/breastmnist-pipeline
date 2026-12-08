"""Bloque 5, parte B, opción B2: denoising.

Enunciado v5: «comparación de al menos cuatro métodos (gaussiano, mediana, TV, wavelet, NL-means) con barrido del
parámetro principal, identificando el óptimo por PSNR y el óptimo por inspección visual, y explicando la
discrepancia». Aquí van los cinco.

- Imágenes: las 78 de validación a 128 × 128 px (la misma versión `size=128` del B3). A 28 px cada imagen tiene
  784 píxeles y un filtro de 3 × 3 ya abarca una parte grande de la lesión, así que el barrido apenas tendría
  margen. El test no se usa.
- Referencia: la imagen original. Ojo, ya trae su propio ruido (speckle de la ecografía) y su compresión: el PSNR
  mide el parecido con esa imagen, no con una «verdad» sin ruido. Es una limitación que hay que decir.
- Ruido añadido: los mismos dos que en el B1 (`preprocesado.RUIDOS`), para que haya continuidad:
  gaussiano (aditivo, varianza 0,01 → σ = 0,1) y speckle (multiplicativo, x + x·n con varianza 0,05), que es el
  tipo de ruido propio de la ecografía.
- Métricas: PSNR (dB, rango 1) y SSIM frente a la original, media ± desviación entre las 78 imágenes.
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from skimage.restoration import cycle_spin, denoise_nl_means, denoise_tv_chambolle, denoise_wavelet, estimate_sigma


def _nlm(im, f):
    # Parches de 5 × 5 y búsqueda de 13 × 13 (patch_distance 6): los del ejemplo de NL-means de scikit-image.
    s = estimate_sigma(im)
    return denoise_nl_means(im, h=f * s, sigma=s, patch_size=5, patch_distance=6, fast_mode=True)


WAVELET = "db2"     # familia de wavelet: ver comparar_wavelets (db1, la de por defecto, deja bloques cuadrados)
DESPLAZAMIENTOS = 3  # cycle spinning: se filtra la imagen desplazada 0–3 px en cada eje (16 versiones) y se promedia.
# En el ejemplo de cycle spinning de scikit-image (max_shifts 0, 1, 3 y 5), casi toda la ganancia llega con 3
# (27,6 dB frente a 27,66 con 5), así que más desplazamientos solo cuestan tiempo.


def _wav(im, p, wavelet=None):
    """Wavelet sin cycle spinning (umbral suave, BayesShrink)."""
    return denoise_wavelet(im, sigma=p, mode="soft", method="BayesShrink", rescale_sigma=True,
                           wavelet=wavelet or WAVELET)


def _wav_cs(im, p, wavelet=None):
    """Wavelet con cycle spinning (`skimage.restoration.cycle_spin`). La wavelet discreta no es invariante a
    desplazamientos: al quitar coeficientes deja bloques alineados con la rejilla de la transformada. Filtrar la
    imagen desplazada varias veces y promediar (deshaciendo cada desplazamiento) reparte esos bloques y los borra.
    Es lo que se adopta en el barrido (ver comparar_cycle_spin)."""
    return cycle_spin(im, func=_wav, max_shifts=DESPLAZAMIENTOS, func_kw=dict(p=p, wavelet=wavelet),
                      channel_axis=None, workers=1)


# nombre → (parámetro, valores del barrido, función(imagen en [0, 1], valor) → imagen en [0, 1])
# Los valores van de «casi no filtra» a «filtra de más», para que el óptimo quede dentro del barrido.
METODOS = {
    "Gaussiano": ("σ (px)", [0.5, 0.75, 1.0, 1.5, 2.0, 3.0],
                  lambda im, p: ndi.gaussian_filter(im, p)),
    "Mediana": ("ventana (px)", [3, 5, 7, 9],     # 3 es la ventana más pequeña que filtra
                lambda im, p: ndi.median_filter(im, size=int(p))),
    "TV (variación total)": ("peso", [0.02, 0.05, 0.1, 0.2, 0.3, 0.5],
                             lambda im, p: denoise_tv_chambolle(im, weight=p)),
    "Wavelet": ("σ del umbral", [0.02, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3],
                lambda im, p: _wav_cs(im, p)),
    "NL-means": ("h / σ estimada", [0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5],
                 lambda im, p: _nlm(im, p)),
}


def psnr(ref, im):
    return peak_signal_noise_ratio(ref, im, data_range=1.0)


def ssim(ref, im):
    return structural_similarity(ref, im, data_range=1.0)


def barrido(limpias, ruidosas, metodos=METODOS):
    """Aplica cada método con cada valor de su parámetro a todas las imágenes ruidosas y mide PSNR y SSIM frente
    a su limpia. Devuelve una tabla con una fila por (método, valor, imagen)."""
    filas = []
    for i, (ref, ru) in enumerate(zip(limpias, ruidosas)):
        filas.append({"metodo": "Sin filtrar (ruidosa)", "parametro": "—", "valor": np.nan, "imagen": i,
                      "psnr": psnr(ref, ru), "ssim": ssim(ref, ru)})
        for nombre, (par, valores, fn) in metodos.items():
            for v in valores:
                out = np.clip(fn(ru, v), 0, 1)
                filas.append({"metodo": nombre, "parametro": par, "valor": v, "imagen": i,
                              "psnr": psnr(ref, out), "ssim": ssim(ref, out)})
    return pd.DataFrame(filas)


def resumen_barrido(df):
    """Media y desviación de PSNR y SSIM por (método, valor)."""
    return (df.groupby(["metodo", "parametro", "valor"], dropna=False, sort=False)
              .agg(psnr_media=("psnr", "mean"), psnr_desv=("psnr", lambda v: v.std(ddof=0)),
                   ssim_media=("ssim", "mean"), ssim_desv=("ssim", lambda v: v.std(ddof=0)))
              .reset_index())


def optimos(res):
    """Para cada método, el valor con mayor PSNR medio y el valor con mayor SSIM medio."""
    filas = []
    for m, g in res[res.metodo != "Sin filtrar (ruidosa)"].groupby("metodo", sort=False):
        bp, bs = g.loc[g.psnr_media.idxmax()], g.loc[g.ssim_media.idxmax()]
        filas.append({"metodo": m, "parametro": bp.parametro,
                      "optimo_psnr": bp.valor, "psnr_en_optimo": bp.psnr_media, "ssim_en_optimo_psnr": bp.ssim_media,
                      "optimo_ssim": bs.valor, "ssim_en_optimo": bs.ssim_media, "psnr_en_optimo_ssim": bs.psnr_media})
    return pd.DataFrame(filas)


def sigma_real(X01):
    """σ del ruido de cada imagen (en intensidades de [0, 1]) con el estimador robusto de Donoho
    (`estimate_sigma`, el mismo que usó el B1 a 28 px)."""
    return np.array([estimate_sigma(im) for im in X01])


def comparar_wavelets(limpias, ruidosas, familias=("db1", "db2", "sym4"), sigma=0.1):
    """PSNR y SSIM medios del denoising wavelet con cada familia, al σ del umbral dado. db1 (Haar) es la de por
    defecto de scikit-image: sus funciones son escalones, así que al quitar detalle deja bloques cuadrados; db2 y
    sym4 son más suaves."""
    filas = []
    for w in familias:
        outs = [np.clip(_wav(r, sigma, w), 0, 1) for r in ruidosas]
        filas.append({"familia": w, "psnr_media": np.mean([psnr(l, o) for l, o in zip(limpias, outs)]),
                      "ssim_media": np.mean([ssim(l, o) for l, o in zip(limpias, outs)])})
    return pd.DataFrame(filas)


def comparar_cycle_spin(limpias, ruidosas, sigmas=(0.05, 0.1, 0.15, 0.2)):
    """Wavelet con y sin cycle spinning, imagen a imagen: diferencia emparejada de PSNR (con − sin), su desviación
    y en cuántas imágenes gana el cycle spinning."""
    filas = []
    for p in sigmas:
        sin = np.array([psnr(l, np.clip(_wav(r, p), 0, 1)) for l, r in zip(limpias, ruidosas)])
        con = np.array([psnr(l, np.clip(_wav_cs(r, p), 0, 1)) for l, r in zip(limpias, ruidosas)])
        d = con - sin
        filas.append({"σ del umbral": p, "PSNR sin": sin.mean(), "PSNR con": con.mean(), "diferencia media": d.mean(),
                      "desv. de la diferencia": d.std(), "imágenes en que gana con": int((d > 0).sum()), "n": len(d)})
    return pd.DataFrame(filas)


def emparejada(df_img, metodo, a, b):
    """Compara dos valores del parámetro de un método imagen a imagen (las mismas imágenes y el mismo ruido):
    diferencia de PSNR (a − b) con su media y su desviación, en cuántas imágenes gana cada valor por PSNR y en
    cuántas tiene más SSIM cada uno. Sirve para saber si la ventaja de un valor es consistente o se debe a unas
    pocas imágenes (la desviación entre imágenes no responde a eso)."""
    g = df_img[df_img.metodo == metodo]
    pa = g[g.valor == a].sort_values("imagen")
    pb = g[g.valor == b].sort_values("imagen")
    d = pa.psnr.to_numpy() - pb.psnr.to_numpy()
    ds = pa.ssim.to_numpy() - pb.ssim.to_numpy()
    return {"método": metodo, "a": a, "b": b, "PSNR a − b (dB)": d.mean(), "desv. de la diferencia": d.std(),
            "gana a por PSNR": int((d > 0).sum()), "gana b por PSNR": int((d < 0).sum()),
            "más SSIM con a": int((ds > 0).sum()), "más SSIM con b": int((ds < 0).sum()), "n": len(d)}
