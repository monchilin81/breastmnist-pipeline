"""Bloque 6: validación, interpretabilidad y despliegue.

Todo se aplica a la CNN fine-tuned del Bloque 2 (la variante y la semilla elegidas en el B2, guardadas en
`modelos/B2_finetuning.pt` y descritas en `resultados/B2/modelo_finetuning.json`): es el modelo que se desplegaría. Entrada: imagen de 28 px en [0, 1] → 128 px
bicúbica, gris repetido a 3 canales y normalización de ImageNet (`cnn.tensores_resnet`), igual que en el B2.
Clase positiva = maligno (1), ver `src/datos.py`.
"""
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from sklearn.metrics import f1_score
from sklearn.metrics import pairwise_distances

from src import cnn
from utils.utils_proyecto import vpp_npv

POSITIVA = 1   # maligno


# ------------------------------------------------------------------ Modelo
def cargar_modelo(ruta, n_bloques=1, disp="cpu"):
    """La ResNet-18 del B2 con sus pesos guardados, en modo evaluación."""
    m = cnn.crear_resnet(n_bloques)
    m.load_state_dict(torch.load(ruta, map_location="cpu"))
    return m.to(disp).eval()


def prob_maligno(modelo, X01, disp, bs=128):
    """Probabilidad de «maligno» (softmax de la clase 1) para imágenes de 28 px en [0, 1]."""
    return cnn.predecir(modelo, cnn.tensores_resnet(X01), disp, bs)[:, POSITIVA]


# --------------------------------------------------------------- Métricas
def metricas_umbral(y, p, umbral):
    """Sensibilidad, especificidad, VPP, F1 macro y matriz de confusión con un umbral sobre p(maligno)."""
    pred = (p >= umbral).astype(int)
    vp = int(((pred == 1) & (y == 1)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    vn = int(((pred == 0) & (y == 0)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    return {"umbral": umbral, "sensibilidad": vp / max(vp + fn, 1), "especificidad": vn / max(vn + fp, 1),
            "vpp_dataset": vp / max(vp + fp, 1), "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
            "VP": vp, "FN": fn, "VN": vn, "FP": fp}


def wilson(k, n, z=1.96):
    """Intervalo de confianza del 95 % de una proporción k/n (Wilson). Con 42 malignas en test, la sensibilidad
    tiene un intervalo ancho: hay que darlo junto al número."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    h = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return (c - h, c + h)


# ----------------------------------------------------- 6.4 Umbral clínico
def umbral_sensibilidad(y, p, sens_min=0.90):
    """El umbral MÁS ALTO que mantiene la sensibilidad ≥ sens_min en estas imágenes (criterio propuesto en el
    correo del 30 nov). Cuanto más alto el umbral, menos falsos positivos: se busca el más exigente que aún
    detecta el 90 % de las malignas. Los candidatos son las probabilidades de las propias malignas."""
    cand = np.sort(np.unique(p[y == 1]))[::-1]
    for t in cand:
        if (p[y == 1] >= t).mean() >= sens_min:
            return float(t)
    return float(cand[-1])


def umbral_especificidad(y, p, esp_min=0.97):
    """El umbral MÁS BAJO que mantiene la especificidad ≥ esp_min en estas imágenes. Sirve para ver qué costaría
    acercarse al 3 % de rellamadas por falsos positivos del cribado de mama: con una prevalencia de pocos casos por
    mil, las falsas rellamadas son ≈ (1 − especificidad), así que hace falta una especificidad ≥ 0,97."""
    for t in np.sort(np.unique(p)):
        if (p[y == 0] < t).mean() >= esp_min:
            return float(t)
    return float(np.max(p) + 1e-6)


def umbral_youden(y, p):
    """Umbral que maximiza sensibilidad + especificidad − 1 (índice de Youden), solo como comparación."""
    cand = np.unique(p)
    j = [(p[y == 1] >= t).mean() + (p[y == 0] < t).mean() - 1 for t in cand]
    return float(cand[int(np.argmax(j))])


def tabla_vpp(sens, esp, prevalencias):
    filas = []
    for nombre, prev in prevalencias.items():
        vpp, vpn = vpp_npv(sens, esp, prev)
        filas.append({"escenario": nombre, "prevalencia": prev, "VPP": vpp, "VPN": vpn,
                      "por 10.000 cribadas: VP": sens * prev * 1e4, "FP": (1 - esp) * (1 - prev) * 1e4,
                      "FN": (1 - sens) * prev * 1e4, "falsas rellamadas (%)": (1 - esp) * (1 - prev) * 100})
    return pd.DataFrame(filas)


# ---------------------------------------------------------- 6.1 Grad-CAM
class GradCAM:
    """Grad-CAM sobre la última capa convolucional (`layer4[-1]`), como en el código del enunciado:
    pesos = media espacial del gradiente de la puntuación de la clase; mapa = ReLU(Σ pesos · activaciones),
    interpolado a la entrada y normalizado a [0, 1]. Con entrada de 128 px, layer4 tiene 4 × 4 posiciones:
    el mapa es grueso y hay que interpretar zonas, no píxeles."""

    def __init__(self, modelo):
        self.m = modelo.cpu().eval()
        self.act, self.grad = {}, {}
        capa = self.m.layer4[-1]
        capa.register_forward_hook(self._guardar)

    def _guardar(self, mod, entrada, salida):
        self.act["v"] = salida
        salida.register_hook(lambda g: self.grad.update(v=g))

    def __call__(self, x, clase=POSITIVA):
        """x: tensor (1, 3, H, W) ya normalizado. Devuelve el mapa (H, W) en [0, 1] y p(clase)."""
        self.m.zero_grad()
        x = x.clone().requires_grad_(True)
        salida = self.m(x)
        salida[0, clase].backward()
        pesos = self.grad["v"].mean(dim=(2, 3), keepdim=True)
        mapa = torch.relu((pesos * self.act["v"]).sum(1, keepdim=True))
        mapa = F.interpolate(mapa, x.shape[-2:], mode="bilinear", align_corners=False)
        mapa = mapa - mapa.min()
        p = F.softmax(salida, 1)[0, clase].item()
        return (mapa / (mapa.max() + 1e-8))[0, 0].detach().numpy(), p


def mapas_gradcam(gc, X01):
    T = cnn.tensores_resnet(X01)
    out = [gc(T[i:i + 1]) for i in range(len(T))]
    return np.stack([o[0] for o in out]), np.array([o[1] for o in out])


# --------------------------------------------- 6.2 Degradaciones de dominio
def ruido_gaussiano(X, sigma, semilla):
    rng = np.random.default_rng(semilla)
    return np.clip(X + rng.normal(0, sigma, X.shape), 0, 1).astype(np.float32)


def speckle(X, sigma, semilla):
    """Ruido multiplicativo, el propio de la ecografía: x · (1 + σ·n), con n normal(0, 1)."""
    rng = np.random.default_rng(semilla)
    return np.clip(X * (1 + rng.normal(0, sigma, X.shape)), 0, 1).astype(np.float32)


def gamma(X, g, semilla=None):
    """Cambio de la curva de grises: g < 1 aclara, g > 1 oscurece (otro protocolo o ganancia del ecógrafo)."""
    return np.power(np.clip(X, 0, 1), g).astype(np.float32)


def resolucion(X, tam, semilla=None):
    """Reduce a tam × tam px (media por área) y vuelve a 28 px con bicúbica: equipo de menor resolución."""
    n = X.shape[-1]
    if tam >= n:
        return X.astype(np.float32)
    return np.stack([np.clip(cv2.resize(cv2.resize(im, (tam, tam), interpolation=cv2.INTER_AREA), (n, n),
                                        interpolation=cv2.INTER_CUBIC), 0, 1) for im in X.astype(np.float32)])


def desenfoque(X, sigma, semilla=None):
    """Desenfoque gaussiano de σ píxeles (de la rejilla de 28): mal enfoque o un equipo con menos nitidez.
    (No simula el movimiento, que emborrona en una sola dirección.)"""
    if sigma == 0:
        return X.astype(np.float32)
    return np.stack([ndi.gaussian_filter(im, sigma) for im in X.astype(np.float32)])


# nombre → función, niveles (el primero es «sin degradar»), si es aleatoria, qué simula y unidad.
# Niveles: los del cuaderno de referencia del proyecto (ruido 5–50 sobre 255, gamma 1,3–3, reducción de resolución
# ×1,5 a ×5,6, desenfoque σ 0,5–2 px), más niveles finos al principio para que el límite de uso no lo fije el primer
# escalón de la rejilla. Gamma también por debajo de 1 (1/γ de los mismos niveles), porque la ganancia del ecógrafo
# puede aclarar u oscurecer. Speckle: la misma rejilla relativa que el ruido, hasta σ 0,5.
DEGRADACIONES = {
    "Ruido gaussiano": (ruido_gaussiano, [0.0, 0.005, 0.01, 0.015, 0.02, 0.04, 0.08, 0.14, 0.20], True,
                        "otro detector, menor señal", "σ (intensidad en [0, 1])"),
    "Speckle (multiplicativo)": (speckle, [0.0, 0.025, 0.05, 0.075, 0.1, 0.2, 0.3, 0.4, 0.5], True,
                                 "más speckle: otra sonda u otra frecuencia", "σ relativo"),
    "Gamma (contraste)": (gamma, [1.0, 0.87, 0.77, 0.63, 0.5, 0.4, 0.33, 1.15, 1.3, 1.6, 2.0, 2.5, 3.0], False,
                          "otro protocolo o ganancia", "γ"),
    "Resolución": (resolucion, [28, 26, 24, 21, 19, 14, 9, 7, 5], False, "equipo de menor resolución",
                   "lado efectivo (px de 28)"),
    "Desenfoque": (desenfoque, [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0], False, "mal enfoque o menos nitidez",
                   "σ (px de 28)"),
}


def curvas_degradacion(prob_fn, X, y, umbral_clinico, semillas=(0, 1, 2), degradaciones=DEGRADACIONES):
    """Para cada degradación y nivel: F1 macro con el umbral 0,5 (como en el B2) y sensibilidad, especificidad y
    F1 macro con el umbral clínico. Las degradaciones aleatorias se repiten con 3 semillas de ruido."""
    filas = []
    for nombre, (fn, niveles, aleatoria, _, _) in degradaciones.items():
        for k, nivel in enumerate(niveles):
            for s in (semillas if aleatoria else (0,)):
                p = prob_fn(fn(X, nivel, s))
                m05 = f1_score(y, (p >= 0.5).astype(int), average="macro", zero_division=0)
                mc = metricas_umbral(y, p, umbral_clinico)
                filas.append({"degradacion": nombre, "orden": k, "nivel": nivel, "semilla": s, "f1_macro_05": m05,
                              "f1_macro_clin": mc["f1_macro"], "sensibilidad_clin": mc["sensibilidad"],
                              "especificidad_clin": mc["especificidad"], "p_media": float(p.mean()),
                              "positivos_05": float((p >= 0.5).mean())})
    return pd.DataFrame(filas)


def limite_uso(df, metrica="f1_macro_05", tolerancia=0.05):
    """Por degradación: valor sin degradar, peor valor, y primer nivel en que la media cae más de `tolerancia`
    por debajo del valor sin degradar (a partir de ahí el sistema no debería usarse). La gamma tiene niveles a
    los dos lados de 1 y se mira cada lado por separado."""
    filas = []
    for nombre, g in df.groupby("degradacion", sort=False):
        media = g.groupby(["orden", "nivel"])[metrica].mean().reset_index().sort_values("orden")
        limpio = float(media.iloc[0][metrica])
        lados = [media]
        if nombre.startswith("Gamma"):
            lados = [media[media.nivel <= 1], pd.concat([media.iloc[:1], media[media.nivel > 1]])]
        for lado in lados:
            caidos = lado[lado[metrica] < limpio - tolerancia]
            previo = lado[lado.orden < caidos.iloc[0]["orden"]] if len(caidos) else lado
            filas.append({"degradacion": nombre + ("" if len(lados) == 1 else (" (γ < 1)" if lado.nivel.min() < 1 else " (γ > 1)")),
                          "F1 sin degradar": limpio, "peor F1": float(lado[metrica].min()),
                          "nivel del peor": lado.loc[lado[metrica].idxmin(), "nivel"],
                          "caída máxima": limpio - float(lado[metrica].min()),
                          "último nivel aceptable": previo.iloc[-1]["nivel"],
                          "primer nivel con caída > tolerancia": (caidos.iloc[0]["nivel"] if len(caidos) else "ninguno")})
    return pd.DataFrame(filas)


# ------------------------------------------------ 6.3 Casi gemelas (fuga)
def umbral_valle(dist, paso=0.25):
    """El mismo criterio que la auditoría del B4 (`caracteristicas.umbral_valle`): el mínimo del histograma de
    distancias al vecino más próximo (intervalos de `paso`) entre el pico de las casi copias (por debajo de la mitad
    de la mediana) y el pico principal; si varios intervalos empatan, el centro de todos ellos."""
    dist = np.asarray(dist, float)
    bordes = np.arange(0, dist.max() + paso, paso)
    h, _ = np.histogram(dist, bordes)
    c = (bordes[:-1] + bordes[1:]) / 2
    mitad = np.median(dist) / 2
    i1 = int(np.argmax(np.where(c < mitad, h, -1)))
    i2 = int(np.argmax(np.where(c >= mitad, h, -1)))
    tramo = np.arange(i1, i2 + 1)
    minimos = tramo[h[tramo] == h[tramo].min()]
    return float(c[minimos].mean())


def casi_gemelas(X_consulta, X_train):
    """Distancia euclídea (28 px en [0, 1]) de cada imagen a la más parecida de train, y la marca de «casi
    idéntica» con el mismo umbral que la auditoría del B4: el valle del histograma de train → otra de train."""
    Pt = X_train.reshape(len(X_train), -1)
    d_tr = pairwise_distances(Pt); np.fill_diagonal(d_tr, np.inf)
    umbral = umbral_valle(d_tr.min(1))
    d = pairwise_distances(X_consulta.reshape(len(X_consulta), -1), Pt).min(1)
    return d, d < umbral, umbral
