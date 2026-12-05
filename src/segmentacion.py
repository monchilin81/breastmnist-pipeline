"""Bloque 3: segmentación clásica, métricas, interobservador y morfología.

Todo se hace en la rejilla de 128 × 128 px: la versión `size=128` de MedMNIST (enunciado v5,
Bloque 3). BreastMNIST no trae tamaño de píxel, así que las distancias (Hausdorff) van en píxeles
de esa rejilla de 128.

La lesión maligna en ecografía es una zona **oscura** (hipoecoica): todos los métodos buscan la
región oscura (gris < umbral, como dice el enunciado para estructuras más oscuras que el fondo).
Como un método no guiado «segmenta lo que ve» (también la sombra acústica de debajo, la grasa o
el fondo oscuro de la parte profunda), los cuatro comparten el mismo paso final, que es una
decisión del grupo: quedarse con la región más cercana al centro de la imagen y rellenar sus
huecos (`seleccionar_lesion`).
"""
import contextlib
import io

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import draw, feature, filters, measure, morphology, segmentation
from sklearn.cluster import KMeans

from utils.utils_proyecto import informe_segmentacion

TAM = 128


# ------------------------------------------------------------------ Entrada
def suavizar(img, sigma):
    """Filtro gaussiano de desviación `sigma` px (rejilla de 128). sigma = 0 → sin suavizar."""
    return filters.gaussian(img, sigma=sigma, preserve_range=True) if sigma > 0 else img


def compensar_profundidad(img):
    """Hipótesis de mejora (ampliación del 3.2): en ecografía la parte profunda (abajo) sale más
    oscura por la atenuación, y los métodos se escapan hacia esa franja oscura. Se resta a cada
    fila su nivel de gris medio (y se suma la media global), de modo que lo que queda oscuro es
    lo que es más oscuro que su propia profundidad. Devuelve la imagen reescalada a [0, 1]."""
    c = img - img.mean(axis=1, keepdims=True) + img.mean()
    return (c - c.min()) / max(float(c.max() - c.min()), 1e-8)


# ------------------------------------------------- Selección de la lesión
def seleccionar_lesion(mascara_o_etiquetas):
    """Paso común a todos los métodos (decisión del grupo): de todas las regiones que da el
    método, se queda con la más cercana al centro de la imagen (distancia del centro al píxel
    más próximo de la región; si dos empatan, la de mayor área) y rellena sus huecos.
    Acepta una máscara booleana (se separa en componentes conexas) o un mapa de etiquetas
    (por ejemplo, las cuencas del watershed; 0 = fondo)."""
    m = np.asarray(mascara_o_etiquetas)
    etiquetas = measure.label(m) if m.dtype == bool else m.astype(int)
    if etiquetas.max() == 0:
        return np.zeros(m.shape, bool)
    cy, cx = (m.shape[0] - 1) / 2, (m.shape[1] - 1) / 2
    mejor = min(measure.regionprops(etiquetas),
                key=lambda r: (np.hypot(r.coords[:, 0] - cy, r.coords[:, 1] - cx).min(), -r.area))
    return ndi.binary_fill_holes(etiquetas == mejor.label)


# ------------------------------------------------------ Métodos clásicos
def otsu(img, sigma=2.0):
    """Umbral de Otsu sobre la imagen suavizada: lesión = píxeles por DEBAJO del umbral (oscuros).
    sigma: suavizado previo en px; quita el «rizado» de la interpolación y el speckle fino."""
    f = suavizar(img, sigma)
    return f < filters.threshold_otsu(f)


def watershed_distancia(img, sigma=2.0, distancia_min=15):
    """Watershed con marcadores por transformada de distancia (enunciado 3.2):
    1) máscara oscura de Otsu; 2) transformada de distancia (cada píxel = distancia al borde);
    3) un marcador en cada máximo local de la distancia separado al menos `distancia_min` px;
    4) watershed sobre −distancia dentro de la máscara. Así la región oscura se parte por sus
    «cuellos» (por ejemplo, entre la lesión y la sombra acústica que cuelga debajo).
    distancia_min grande → pocos marcadores → pocas regiones (menos cortes).
    Devuelve el mapa de cuencas (0 = fondo); `seleccionar_lesion` elige la cuenca central."""
    binaria = otsu(img, sigma)
    dist = ndi.distance_transform_edt(binaria)
    picos = feature.peak_local_max(dist, min_distance=int(distancia_min), labels=measure.label(binaria),
                                   exclude_border=False)
    if len(picos) == 0:
        return binaria
    marcadores = np.zeros(img.shape, int)
    marcadores[tuple(picos.T)] = np.arange(1, len(picos) + 1)
    return segmentation.watershed(-dist, marcadores, mask=binaria)


def circulo_inicial(radio, centro=None, n=200, forma=(TAM, TAM)):
    """Circunferencia de `n` puntos (fila, columna), recortada a la imagen."""
    cy, cx = centro if centro is not None else ((forma[0] - 1) / 2, (forma[1] - 1) / 2)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c = np.c_[cy + radio * np.sin(t), cx + radio * np.cos(t)]
    return np.clip(c, 0, np.array(forma) - 1)


def circulo_fijo(radio=40, forma=(TAM, TAM)):
    """Línea base trivial del B3: el mismo círculo relleno de `radio` px en el centro, para TODAS las imágenes
    (no mira la imagen). Sirve para saber cuánto Dice se consigue solo con «la lesión suele estar en el centro».
    Por defecto, radio 40 px: el círculo inicial del snake elegido en 3.2 («centro40»)."""
    m = np.zeros(forma, bool)
    rr, cc = draw.disk(((forma[0] - 1) / 2, (forma[1] - 1) / 2), radio, shape=forma)
    m[rr, cc] = True
    return m


def inicio_snake(img, inicio):
    """Cómo se coloca el círculo inicial del snake (el enunciado pide explicarlo; el snake tiene que
    empezar ALREDEDOR de la estructura):
    - "centro20" / "centro30" / "centro40": círculo de radio 20, 30 o 40 px en el centro de la imagen
      (en las ecografías de BreastMNIST la lesión suele estar hacia el centro, pero no siempre);
    - "region": círculo centrado en la región oscura central que da un Otsu muy suavizado (σ = 4 px),
      con un radio 1,2 veces el radio equivalente de esa región (radio de un círculo de su misma área,
      entre 8 y 60 px), para que la curva empiece un poco por fuera del objeto y se cierre sobre él."""
    if inicio.startswith("centro"):
        return circulo_inicial(float(inicio[len("centro"):]), forma=img.shape)
    r = seleccionar_lesion(otsu(img, 4.0))
    if not r.any():
        return circulo_inicial(30, forma=img.shape)
    cy, cx = np.argwhere(r).mean(axis=0)
    radio = float(np.clip(1.2 * np.sqrt(r.sum() / np.pi), 8, 60))
    return circulo_inicial(radio, centro=(cy, cx), forma=img.shape)


def snake(img, sigma=3.0, inicio="region", iteraciones=300, alpha=0.01, beta=1.0, gamma=0.01, devolver_contorno=False):
    """Contorno activo clásico (`skimage.segmentation.active_contour`): una curva cerrada que
    empieza en un círculo (`inicio_snake`) y se deforma `iteraciones` veces hacia los bordes de la
    imagen suavizada (w_edge = 1), frenada por su elasticidad (alpha: cuánto se encoge) y su rigidez
    (beta: cuánto se resiste a doblarse). gamma = paso temporal.
    sigma = 3 px: el snake necesita un gradiente suave que «lo arrastre» desde unos píxeles de distancia.
    Iteraciones: varios cientos (Lara: ni 10 ni 1500); con pocas no llega al borde."""
    f = suavizar(img, sigma)
    ini = inicio_snake(img, inicio)
    c = segmentation.active_contour(f, ini, alpha=alpha, beta=beta, gamma=gamma, w_line=0.0, w_edge=1.0,
                                    max_px_move=1.0, max_num_iter=int(iteraciones))
    m = np.zeros(img.shape, bool)
    rr, cc = draw.polygon(c[:, 0], c[:, 1], img.shape)
    m[rr, cc] = True
    return (m, c, ini) if devolver_contorno else m


def kmeans(img, sigma=2.0, k=3, semilla=0):
    """k-means sobre el nivel de gris (imagen suavizada): k grupos de intensidad; la lesión es el
    grupo de media más oscura. Con k = 2 equivale casi a Otsu (Otsu = minimizar la varianza dentro
    de las dos clases, que es lo que hace k-means en 1D); con k = 3 o 4 se separa la lesión de los
    grises intermedios (tejido, sombra suave)."""
    f = suavizar(img, sigma)
    km = KMeans(n_clusters=int(k), n_init=10, random_state=semilla).fit(f.reshape(-1, 1))
    return (km.labels_ == int(np.argmin(km.cluster_centers_.ravel()))).reshape(img.shape)


# nombre → (función, parámetros por defecto, barrido). Los valores por defecto se fijan ANTES de ver
# el gold (a priori, explicados en cada función); el barrido se evalúa contra el gold cuando exista.
METODOS = {
    "Otsu": (otsu, dict(sigma=2.0), dict(sigma=[0.0, 1.0, 2.0, 4.0, 8.0])),
    "Watershed (marcadores por distancia)": (watershed_distancia, dict(sigma=2.0, distancia_min=15),
                                             dict(distancia_min=[5, 10, 15, 20, 30])),
    "Snake (contorno activo)": (snake, dict(sigma=3.0, inicio="region", iteraciones=300),
                                dict(inicio=["region", "centro20", "centro30", "centro40"], iteraciones=[100, 300, 600])),
    "k-means": (kmeans, dict(sigma=2.0, k=3), dict(k=[2, 3, 4])),
}


def segmentar(metodo, img, profundidad=False, **params):
    """Máscara final de un método: método → selección de la región central + relleno de huecos.
    profundidad=True aplica antes `compensar_profundidad` (hipótesis de la ampliación)."""
    fn, defecto, _ = METODOS[metodo]
    entrada = compensar_profundidad(img) if profundidad else img
    return seleccionar_lesion(fn(entrada, **{**defecto, **params}))


def segmentar_lote(metodo, X, profundidad=False, **params):
    return np.stack([segmentar(metodo, im, profundidad, **params) for im in X])


def rejilla(barrido):
    """Lista de combinaciones de parámetros de un barrido {param: [valores]}."""
    claves = list(barrido)
    combos = [{}]
    for k in claves:
        combos = [{**c, k: v} for c in combos for v in barrido[k]]
    return combos


def texto_params(p):
    return ", ".join(f"{k}={v}" for k, v in p.items())


# ------------------------------------------------- Morfología (3.4 y 1.5)
def apertura(m, r):
    """Erosión + dilatación con un disco de radio r px: quita salientes y islas finas (< 2r)."""
    return morphology.opening(np.asarray(m, bool), morphology.disk(r)) if r > 0 else m.copy()


def cierre(m, r):
    """Dilatación + erosión con un disco de radio r px: tapa entrantes y huecos estrechos (< 2r)."""
    return morphology.closing(np.asarray(m, bool), morphology.disk(r)) if r > 0 else m.copy()


def tophat_umbral_relleno(img, radio=20, sigma=2.0, factor=0.75):
    """Morfología del antiguo apartado 1.5 (Lara la pasó al B3 el 10 nov), como ampliación:
    1) top-hat negro (cierre − imagen) con un disco de `radio` px: realza lo oscuro que es más
       pequeño que el disco (la lesión) y apaga la variación lenta del fondo;
    2) umbral «ligero»: `factor` × umbral de Otsu del top-hat (por debajo de Otsu, para no perder
       el borde difuso de la lesión);
    3) región central + relleno de huecos (`seleccionar_lesion`)."""
    f = suavizar(img, sigma)
    th = morphology.black_tophat(f, morphology.disk(int(radio)))
    return seleccionar_lesion(th > factor * filters.threshold_otsu(th))


# ------------------------------------------------------------- Métricas
def _borde(m):
    return m & ~ndi.binary_erosion(m)


def hausdorff95(a, b):
    """Hausdorff al percentil 95 entre los bordes de dos máscaras (px de la rejilla de 128).
    El Hausdorff clásico (máximo) lo decide el peor píxel; el HD95 descarta el 5 % más lejano y es
    menos sensible a una isla suelta. Vacía frente a no vacía → inf."""
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    if not a.any() and not b.any():
        return 0.0
    if not a.any() or not b.any():
        return np.inf
    ba, bb = _borde(a), _borde(b)
    da = ndi.distance_transform_edt(~bb)[ba]      # de cada píxel del borde de a al borde de b
    db = ndi.distance_transform_edt(~ba)[bb]
    return float(max(np.percentile(da, 95), np.percentile(db, 95)))


def evaluar(pred, gt, nombre=""):
    """Métricas estándar del proyecto (`informe_segmentacion` del Anexo I, sin imprimir) + HD95
    + área predicha y de referencia y píxeles falsos positivos / falsos negativos (px de la
    rejilla de 128), que dicen de qué tipo es el error de cada método."""
    p, g = np.asarray(pred, bool), np.asarray(gt, bool)
    with contextlib.redirect_stdout(io.StringIO()):
        r = informe_segmentacion(p, g, nombre=nombre)
    r = {k: (float(v) if k != "metodo" else v) for k, v in r.items()}
    r["hd95"] = hausdorff95(p, g)
    r["area_pred"], r["area_ref"] = int(p.sum()), int(g.sum())
    r["fp_px"], r["fn_px"] = int((p & ~g).sum()), int((~p & g).sum())
    return r


def evaluar_lote(preds, gts, nombre, **extra):
    """Una fila por imagen (imagen = 1…15)."""
    return pd.DataFrame([{**evaluar(p, g, nombre), "imagen": i + 1, **extra}
                         for i, (p, g) in enumerate(zip(preds, gts))])


def resumir(df, por="metodo"):
    """Media ± desviación entre imágenes de cada métrica. Hausdorff/HD95: media de los finitos y
    nº de imágenes con máscara vacía (HD = inf), que se cuentan aparte en vez de esconderse."""
    filas = []
    for clave, g in df.groupby(por, sort=False):
        f = {por: clave} if isinstance(por, str) else dict(zip(por, clave))
        for m in ("dice", "iou", "hausdorff", "hd95", "sensibilidad", "especificidad"):
            v = g[m].to_numpy(float); v = v[np.isfinite(v)]
            f[f"{m}_media"], f[f"{m}_desv"] = (float(v.mean()), float(v.std())) if len(v) else (np.nan, np.nan)
        if "fp_px" in g:
            f["fp_px_media"], f["fn_px_media"] = float(g["fp_px"].mean()), float(g["fn_px"].mean())
        f["vacias"] = int((~np.isfinite(g["hausdorff"].to_numpy(float))).sum())
        f["n"] = len(g)
        filas.append(f)
    return pd.DataFrame(filas)


def fmt(media, desv, d=3):
    return "—" if not np.isfinite(media) else f"{media:.{d}f} ± {desv:.{d}f}"


# ------------------------------------------------- Interobservador (3.1)
def metricas_pares(anot):
    """Dice, IoU, Hausdorff y HD95 entre cada par de anotadores, imagen a imagen.
    anot: {letra: array (15, 128, 128) bool}."""
    letras = sorted(anot)
    filas = []
    for i, a in enumerate(letras):
        for b in letras[i + 1:]:
            df = evaluar_lote(anot[a], anot[b], f"{a}-{b}")
            filas.append(df.assign(par=f"{a}-{b}"))
    return pd.concat(filas, ignore_index=True)


def consenso(anot, minimo=2):
    """Voto mayoritario: un píxel es lesión si al menos `minimo` de los anotadores lo marcaron."""
    return np.sum([anot[k].astype(int) for k in sorted(anot)], axis=0) >= minimo


def mapa_votos(anot):
    """Cuántos anotadores marcaron cada píxel (0–3)."""
    return np.sum([anot[k].astype(int) for k in sorted(anot)], axis=0)


# ------------------------------------------------- Criterios de decisión
MINIMO_DICE = 0.01     # diferencia de Dice por debajo de la cual dos resultados se consideran iguales (decisión del grupo)


def error_tipico_emparejado(a, b):
    """Diferencia media (a − b) imagen a imagen y su error típico (desviación / √n)."""
    d = np.asarray(a, float) - np.asarray(b, float)
    et = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
    return float(d.mean()), et


def elegir_mejor(df_img, metodos):
    """Criterio escrito para elegir el mejor método (decisión del grupo):
    1) gana el de mayor Dice medio sobre las 15 gold;
    2) si el segundo está a menos de un error típico emparejado del primero (diferencia imagen a
       imagen / √15) o a menos de MINIMO_DICE (0,01), se consideran empatados y desempata el menor HD95 medio (el que se equivoca
       menos lejos del borde de verdad).
    Devuelve (ganador, explicación)."""
    dice = {m: df_img[df_img.metodo == m].sort_values("imagen")["dice"].to_numpy() for m in metodos}
    hd95 = {}
    for m in metodos:
        v = df_img[df_img.metodo == m]["hd95"].to_numpy(float)
        hd95[m] = float(v[np.isfinite(v)].mean()) if np.isfinite(v).any() else np.inf
    orden = sorted(metodos, key=lambda m: -dice[m].mean())
    primero, segundo = orden[0], orden[1]
    dif, et = error_tipico_emparejado(dice[primero], dice[segundo])
    if dif > max(et, MINIMO_DICE):
        return primero, (f"«{primero}» tiene el mayor Dice medio ({dice[primero].mean():.3f}) y supera al segundo "
                         f"(«{segundo}», {dice[segundo].mean():.3f}) en {dif:.3f}, más que el error típico emparejado ({et:.3f}) "
                         f"y que el mínimo relevante ({MINIMO_DICE}).")
    ganador = min((primero, segundo), key=lambda m: hd95[m])
    return ganador, (f"«{primero}» ({dice[primero].mean():.3f}) y «{segundo}» ({dice[segundo].mean():.3f}) empatan en Dice "
                     f"(diferencia {dif:.3f} ≤ máx(error típico {et:.3f}, mínimo {MINIMO_DICE})); desempata el HD95 medio: "
                     f"{hd95[primero]:.1f} frente a {hd95[segundo]:.1f} px → «{ganador}».")


def mejora_clara(dice_con, dice_sin):
    """Regla para adoptar un cambio (morfología, compensación de profundidad): la mejora media de
    Dice imagen a imagen tiene que ser mayor que su error típico emparejado Y que MINIMO_DICE
    (0,01): una mejora de milésimas no cambia nada aunque sea muy regular entre imágenes."""
    dif, et = error_tipico_emparejado(dice_con, dice_sin)
    return dif > max(et, MINIMO_DICE), dif, et


def concordancia(mascaras):
    """Dice medio entre las máscaras de cada par de métodos (sobre las mismas imágenes).
    Sirve SOLO para la elección provisional mientras no hay gold: el método que más coincide con
    los demás es el «más central», no necesariamente el mejor."""
    nombres = list(mascaras)
    M = pd.DataFrame(np.eye(len(nombres)), index=nombres, columns=nombres)
    for i, a in enumerate(nombres):
        for b in nombres[i + 1:]:
            d = np.mean([evaluar(p, q)["dice"] for p, q in zip(mascaras[a], mascaras[b])])
            M.loc[a, b] = M.loc[b, a] = d
    return M


# ------------------------------------------------------------- Tablas
def a_markdown(df):
    """Tabla en Markdown sin dependencias (no hace falta `tabulate`)."""
    cab = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    filas = ["| " + " | ".join(map(str, r)) + " |" for r in df.astype(str).itertuples(index=False)]
    return "\n".join([cab, sep, *filas]) + "\n"
