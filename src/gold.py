"""Bloque 3: las 15 imágenes gold (las anotan a mano los tres miembros, por separado).

Enunciado v5 (Bloque 3 y Anexo II): las gold son 15 imágenes del split de **test** a 128 × 128 px
(versión `size=128` de MedMNIST), por defecto los índices 0–14; si en una no aparece la estructura,
se sustituye por la siguiente del test y la lista definitiva se indica en la memoria. Lara (correo
del 30 nov): solo malignas y las mismas 15 para los tres. En BreastMNIST la etiqueta «1 = normal o
benigno» no tiene por qué mostrar una masa, así que la regla del grupo es: **las 15 primeras imágenes
malignas del test, en orden de índice**.

La lista está en un solo sitio (`INDICES_GOLD`). Si se cambia una imagen (por ejemplo, porque
ninguno ve la lesión), se edita aquí y en la memoria; `regla_por_defecto` permite comprobarla.
Las gold nunca entran en entrenamiento: solo sirven para evaluar.
"""
import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

TAM = 128
N_GOLD = 15

# Índices del split de test (las 15 primeras malignas). PENDIENTE de que el grupo la confirme.
INDICES_GOLD = [0, 6, 7, 10, 11, 13, 15, 20, 23, 24, 26, 35, 38, 40, 42]

ANOTADORES = ("A", "B", "C")          # A = Damián, B = Lucas, C = Candela


def regla_por_defecto(y_test, n=N_GOLD):
    """Las n primeras imágenes malignas (y = 1 tras invertir las etiquetas) del test, por índice."""
    return np.where(np.asarray(y_test) == 1)[0][:n].tolist()


def nombre(i):
    """Nombre de archivo del Anexo II: img_<i>.png, con i = índice en el split de test."""
    return f"img_{int(i)}"


def exportar(X_test_128, carpeta, indices=INDICES_GOLD):
    """Guarda las imágenes gold (128 px, gris, uint8 tal cual vienen de MedMNIST) como
    img_<i>.png para anotarlas, más una tabla con su posición. Devuelve la tabla."""
    carpeta.mkdir(parents=True, exist_ok=True)
    filas = []
    for k, i in enumerate(indices, start=1):
        cv2.imwrite(str(carpeta / f"{nombre(i)}.png"), np.asarray(X_test_128[i], np.uint8))
        filas.append({"orden": k, "imagen": nombre(i), "indice_test": int(i)})
    tabla = pd.DataFrame(filas)
    tabla.to_csv(carpeta / "indices_gold.csv", index=False)
    return tabla


# ------------------------------------------------- Máscaras de los anotadores
def estado_anotaciones(carpeta_anot, indices=INDICES_GOLD):
    """Qué máscaras faltan: {letra: [nombres que faltan]}. Se esperan
    anotaciones/<A|B|C>/img_<i>.png (128 × 128 px, lesión en blanco 255, fondo negro 0)."""
    return {a: [nombre(i) for i in indices if not (carpeta_anot / a / f"{nombre(i)}.png").is_file()]
            for a in ANOTADORES}


def leer_mascara(ruta, tam=TAM, umbral=128):
    """Lee una máscara PNG y la pasa a booleana (lesión = blanco).
    Admite gris, RGB o RGBA (Photopea/GIMP exportan a veces en color): se promedian los canales de
    color y se umbraliza en 128, así que el suavizado del borde (antialiasing) se reparte al 50 %.
    Devuelve (máscara, fracción de píxeles grises intermedios) para poder avisar si no es binaria."""
    m = cv2.imread(str(ruta), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise ValueError(f"No se puede leer {ruta}")
    if m.ndim == 3:
        m = m[..., :3].mean(axis=2)
    if m.shape != (tam, tam):
        raise ValueError(f"{ruta} mide {m.shape}, y tiene que medir {tam} × {tam} px como la imagen gold")
    intermedios = float(np.mean((m > 10) & (m < 245)))
    return m >= umbral, intermedios


def rellenar_huecos(m):
    """Pinta como lesión los píxeles de fondo completamente rodeados por la máscara (huecos interiores).
    La regla de anotación es «lesión completa y rellena»: un hueco es un punto que se quedó sin pintar,
    no un desacuerdo sobre dónde está la lesión, y sin rellenarlo bajaría el Dice entre anotadores.
    Lo que toca el borde de la imagen o el exterior de la máscara no cambia. Los PNG no se modifican."""
    return ndi.binary_fill_holes(m)


def cargar_anotaciones(carpeta_anot, indices=INDICES_GOLD, rellenar=True, umbral=128):
    """{letra: array (15, 128, 128) bool}, en el orden de `indices`, y una tabla de control
    (área, huecos rellenados y fracción de grises intermedios de cada máscara).
    Con `rellenar=True` (lo que usa el proyecto) se rellenan los huecos interiores igual para A, B y C.
    `umbral`: nivel de gris a partir del cual un píxel es lesión (128 en el proyecto; 1 = cualquier píxel pintado)."""
    anot, filas = {}, []
    for a in ANOTADORES:
        ms = []
        for i in indices:
            m, inter = leer_mascara(carpeta_anot / a / f"{nombre(i)}.png", umbral=umbral)
            relleno = rellenar_huecos(m) if rellenar else m
            ms.append(relleno)
            filas.append({"anotador": a, "imagen": nombre(i), "area_px": int(relleno.sum()),
                          "huecos_rellenados_px": int(relleno.sum() - m.sum()),
                          "grises_intermedios": round(inter, 4)})
        anot[a] = np.stack(ms)
    return anot, pd.DataFrame(filas)


def cargar_tiempos(ruta):
    """tiempos.csv (anotador, imagen, minutos). Vacío si nadie lo ha rellenado todavía."""
    t = pd.read_csv(ruta)
    t["minutos"] = pd.to_numeric(t["minutos"], errors="coerce")
    return t.dropna(subset=["minutos"])
