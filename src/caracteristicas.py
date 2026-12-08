"""Bloque 4: extracción de características (R1, R2, R3 y el control R3c) y clasificación clásica.

Enunciado v5, Bloque 4:
- R1: píxeles crudos (28 × 28 = 784 valores), reducidos con PCA.
- R2: SIFT denso sobre la imagen reescalada ×4 (112 px), rejilla fija de paso 8 (14 × 14 = 196 descriptores
  de 128 valores por imagen) → k-means con k = 128 «palabras visuales» → histograma normalizado de 128 valores.
- R3: los 512 valores de la penúltima capa (`avgpool`) de una ResNet-18 preentrenada en ImageNet, con un
  forward hook; la red no se entrena. Control R3c: la misma arquitectura con pesos aleatorios.
- SVM (con StandardScaler) y Random Forest, validación cruzada estratificada de 5 pliegues sobre train
  (`StratifiedKFold`: BreastMNIST no trae identificador de paciente; respuesta de D. Álvarez, 30 nov).

Reglas contra la fuga de información: todo lo que «aprende» de los datos (PCA, vocabulario de k-means,
escalado y clasificador) va dentro de un `Pipeline` de scikit-learn, así que se ajusta solo con la parte de
entrenamiento de cada pliegue. Los hiperparámetros se eligen con una validación cruzada interna (anidada)
dentro de cada pliegue de entrenamiento. El test no se usa aquí: solo en el cuaderno, una vez, al final.

Clase positiva = maligno (1), ver src/datos.py.
"""
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torchvision
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

IMAGENET_MEDIA = (0.485, 0.456, 0.406)
IMAGENET_DESV = (0.229, 0.224, 0.225)

# ------------------------------------------------------------------ R1: píxeles
def rep_R1(X01, media, desv):
    """(N, 28, 28) en [0, 1] → (N, 784): imagen aplanada y estandarizada con la media y la desviación
    GLOBALES de train (decisión del B1: normalización global, no por imagen ni por píxel)."""
    return ((X01.reshape(len(X01), -1) - media) / desv).astype(np.float32)


# ------------------------------------------------------- R2: SIFT denso + BoVW
TAM_SIFT = 112      # 28 px × 4 (enunciado v5): a 28 px el parche de SIFT (4 × 4 celdas) no tiene píxeles suficientes
PASO_SIFT = 8       # separación de la rejilla en px de 112 → 14 × 14 = 196 puntos por imagen
DIAM_SIFT = 8       # diámetro del parche (KeyPoint.size) en px de 112: igual al paso, parches contiguos sin hueco
K_PALABRAS = 128    # tamaño del vocabulario visual (enunciado v5)


def rejilla_sift(tam=TAM_SIFT, paso=PASO_SIFT, diametro=DIAM_SIFT):
    """Puntos fijos de la rejilla densa: centros en 4, 12, …, 108 px (paso/2 de margen)."""
    return [cv2.KeyPoint(float(x), float(y), float(diametro))
            for y in range(paso // 2, tam, paso) for x in range(paso // 2, tam, paso)]


def descriptores_sift(X_u8, tam=TAM_SIFT):
    """(N, 28, 28) uint8 → (N, 196, 128) float32: SIFT de OpenCV en la rejilla fija, sobre la imagen
    reescalada a 112 px con interpolación bicúbica (la misma que en el enunciado y en el B3).
    SIFT trabaja en escala de grises, que es lo que ya es BreastMNIST."""
    sift = cv2.SIFT_create()
    rejilla = rejilla_sift(tam)
    out = np.empty((len(X_u8), len(rejilla), 128), np.float32)
    for i, im in enumerate(X_u8):
        g = cv2.resize(im, (tam, tam), interpolation=cv2.INTER_CUBIC)
        kp, d = sift.compute(g, rejilla)
        if d is None or len(kp) != len(rejilla):          # OpenCV podría descartar puntos del borde: se comprueba
            raise RuntimeError(f"La imagen {i} no tiene los {len(rejilla)} descriptores de la rejilla")
        out[i] = d
    return out


def puntos_detector(X_u8, tam):
    """Cuántos puntos encuentra el DETECTOR de SIFT (no la rejilla) en cada imagen al tamaño `tam`.
    Sirve para medir por qué el enunciado pide SIFT denso en imágenes pequeñas."""
    sift = cv2.SIFT_create()
    n = []
    for im in X_u8:
        g = im if tam == im.shape[0] else cv2.resize(im, (tam, tam), interpolation=cv2.INTER_CUBIC)
        n.append(len(sift.detect(g, None)))
    return np.array(n)


class BolsaPalabras(BaseEstimator, TransformerMixin):
    """Bolsa de palabras visuales como paso de un Pipeline, para que el vocabulario (k-means) se aprenda
    SOLO con las imágenes de entrenamiento de cada pliegue.

    Entrada: descriptores aplanados (N, n_desc · 128). fit: MiniBatchKMeans con k centros sobre todos los
    descriptores de esas imágenes. transform: cada descriptor se asigna a su palabra más cercana y la imagen
    queda como el histograma de palabras dividido entre n_desc (proporciones que suman 1, como en el enunciado).
    - n_init=3: tres arranques de k-means y se queda el de menor inercia (lo usa el enunciado).
    - batch_size=4096: lotes grandes para que el vocabulario sea estable (hay ~85 000 descriptores en train)."""

    def __init__(self, k=K_PALABRAS, dim=128, random_state=0, n_init=3, batch_size=4096):
        self.k, self.dim, self.random_state, self.n_init, self.batch_size = k, dim, random_state, n_init, batch_size

    def fit(self, X, y=None):
        D = np.asarray(X, np.float32).reshape(-1, self.dim)
        self.km_ = MiniBatchKMeans(n_clusters=self.k, random_state=self.random_state, n_init=self.n_init,
                                   batch_size=self.batch_size).fit(D)
        return self

    def transform(self, X):
        X = np.asarray(X, np.float32)
        n_desc = X.shape[1] // self.dim
        palabras = self.km_.predict(X.reshape(-1, self.dim)).reshape(len(X), n_desc)
        H = np.stack([np.bincount(p, minlength=self.k) for p in palabras]).astype(np.float32)
        return H / n_desc


# --------------------------------------------------------- R3: embeddings CNN
def extractor_resnet(preentrenada=True, semilla=0):
    """ResNet-18 en modo evaluación con un forward hook en `avgpool` (la penúltima capa: 512 valores).
    preentrenada=False es el control R3c: misma arquitectura con la inicialización aleatoria de torchvision,
    fijada con `semilla` para que sea reproducible. Los pesos de ImageNet se leen de la caché de torch
    (los descarga 00_check_entorno.py)."""
    torch.manual_seed(semilla)
    modelo = torchvision.models.resnet18(weights="IMAGENET1K_V1" if preentrenada else None).eval()
    salida = {}
    modelo.avgpool.register_forward_hook(lambda m, entrada, out: salida.update(emb=out.flatten(1)))
    modelo._salida_hook = salida
    return modelo


@torch.no_grad()
def embeddings(modelo, X01, tam=224, modo="bilinear", bs=128):
    """(N, H, W) en [0, 1] → (N, 512). Como en el enunciado: el gris se repite en 3 canales, se interpola a
    224 px (el tamaño con el que se entrenó la ResNet en ImageNet) y se normaliza con la media y la desviación
    de ImageNet (la red aprendió sus filtros con esa normalización; decisión del B1 para la ResNet).
    Se hace por lotes y en CPU, para que el resultado no dependa de la GPU."""
    m = torch.tensor(IMAGENET_MEDIA).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_DESV).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(X01), bs):
        x = torch.tensor(np.asarray(X01[i:i + bs], np.float32)).unsqueeze(1).repeat(1, 3, 1, 1)
        x = F.interpolate(x, size=tam, mode=modo, align_corners=False if modo != "nearest" else None)
        modelo((x - m) / s)
        out.append(modelo._salida_hook["emb"].numpy().copy())
    return np.concatenate(out).astype(np.float32)


@torch.no_grad()
def embeddings_desde_tensor(modelo, T, bs=128):
    """Igual que `embeddings`, pero con la entrada ya preparada como tensor (N, 3, H, W) normalizado
    (por ejemplo, la de 128 px del B2: `cnn.tensores_resnet`)."""
    out = []
    for i in range(0, len(T), bs):
        modelo(T[i:i + bs])
        out.append(modelo._salida_hook["emb"].numpy().copy())
    return np.concatenate(out).astype(np.float32)


def cronometrar(fn, *args, **kw):
    """Devuelve (resultado, segundos)."""
    t0 = time.perf_counter()
    r = fn(*args, **kw)
    return r, time.perf_counter() - t0


# ------------------------------------------------------------- Clasificadores
CLASIFICADORES = ("SVM", "Random Forest")
N_ARBOLES = 200     # el valor del cuaderno de malaria de clase (celda 111); con 50–500 árboles la F1 no cambia (comprobación del cuaderno)


def usa_pca(rep):
    """R1 lleva PCA; «R1 sin PCA» es la comprobación con los 784 píxeles tal cual."""
    return rep.startswith("R1") and "sin PCA" not in rep


def crear_modelo(rep, clf, semilla=0, memoria=None, **params):
    """Pipeline de una representación + un clasificador. Lo que aprende de los datos va dentro.
    - R1: PCA (el número de componentes es un hiperparámetro) → [StandardScaler] → clasificador.
      La PCA va sobre los píxeles con la normalización global del B1, igual para los dos clasificadores.
    - R2: BolsaPalabras (k-means) → [StandardScaler] → clasificador. La entrada son los descriptores SIFT.
    - R3 / R3c: [StandardScaler] → clasificador.
    El StandardScaler solo en la SVM: el enunciado lo exige porque el margen se mide con distancias; el Random
    Forest decide con umbrales por variable y no le afecta la escala.
    - SVM: kernel RBF (frontera curva), gamma='scale' (1 / (n_variables · varianza), el valor por defecto que
      se adapta a la dimensión de cada representación); C y class_weight se eligen por validación cruzada.
    - Random Forest: 200 árboles (cuaderno de malaria), max_features='sqrt' (el valor estándar en clasificación);
      min_samples_leaf y class_weight se eligen por validación cruzada."""
    pasos = []
    if usa_pca(rep):
        pasos.append(("pca", PCA(n_components=params.pop("pca__n_components", 50), random_state=semilla)))
    elif rep.startswith("R2"):
        pasos.append(("bovw", BolsaPalabras(random_state=semilla)))
    if clf == "SVM":
        pasos.append(("escala", StandardScaler()))
        pasos.append(("clf", SVC(kernel="rbf", gamma="scale", random_state=semilla)))
    elif clf == "Random Forest":
        pasos.append(("clf", RandomForestClassifier(n_estimators=N_ARBOLES, max_features="sqrt",
                                                    random_state=semilla, n_jobs=1)))
    elif clf == "Baseline":
        pasos = [("clf", DummyClassifier(strategy="most_frequent"))]
    else:
        raise ValueError(clf)
    modelo = Pipeline(pasos, memory=memoria)
    if params:
        modelo.set_params(**params)
    return modelo


def rejilla_hiper(rep, clf):
    """Hiperparámetros que se eligen con la validación cruzada interna (solo train).
    - C (SVM): de 0,1 (margen ancho, frontera suave) a 100 (pocas violaciones, frontera ajustada), en saltos ×10.
    - min_samples_leaf (RF): 1 (hojas puras, árboles profundos), 3 o 10 (hojas con más imágenes = menos sobreajuste).
    - class_weight: None o 'balanced' (cada error en la clase rara pesa N / (2 · N_clase): con 27 % de malignas,
      una maligna cuenta ~1,9 y una normal/benigna ~0,7).
    - PCA de R1: 20, 50 (el valor del enunciado) o 100 componentes."""
    if clf == "Baseline":
        return {}
    g = {"clf__class_weight": [None, "balanced"]}
    if clf == "SVM":
        g["clf__C"] = [0.1, 1, 10, 100]
    else:
        g["clf__min_samples_leaf"] = [1, 3, 10]
    if usa_pca(rep):
        g["pca__n_components"] = [20, 50, 100]
    return g


def puntuacion(modelo, X):
    """Puntuación continua de «maligno» para la AUC: distancia a la frontera en la SVM (decision_function,
    sin el Platt de probability=True, que es más lento y añade otra CV interna) y probabilidad en el RF."""
    if hasattr(modelo, "decision_function"):
        return modelo.decision_function(X)
    return modelo.predict_proba(X)[:, 1]


# ------------------------------------------------------------------- Métricas
def metricas(y, pred, punt=None):
    """Métricas con maligno = positiva (1): accuracy, F1 macro, F1 de cada clase, AUC, sensibilidad
    (recall de maligno), especificidad (recall de normal/benigno) y VPP (precision de maligno)."""
    f1c = f1_score(y, pred, average=None, labels=[0, 1], zero_division=0)
    r = {"acc": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
         "f1_maligno": f1c[1], "f1_benigno": f1c[0],
         "sensibilidad": recall_score(y, pred, pos_label=1, zero_division=0),
         "especificidad": recall_score(y, pred, pos_label=0, zero_division=0),
         "vpp": precision_score(y, pred, pos_label=1, zero_division=0)}
    r["auc"] = roc_auc_score(y, punt) if punt is not None and len(np.unique(y)) == 2 else np.nan
    return r


def matriz_confusion(y, pred):
    """Filas = verdad, columnas = predicción, orden [normal/benigno, maligno]."""
    return confusion_matrix(y, pred, labels=[0, 1])


# ------------------------------------------------------ Validación cruzada
N_PLIEGUES = 5
N_PLIEGUES_INTERNOS = 3     # CV interna para elegir hiperparámetros: 3 pliegues (≈ 290 imágenes para entrenar)


def cv_anidada(Fe, y, rep, clf, semilla, memoria=None, n_jobs=-1):
    """Validación cruzada estratificada de 5 pliegues sobre train (semilla = barajado de los pliegues y
    del modelo). En cada pliegue, GridSearchCV con 3 pliegues internos elige los hiperparámetros por F1 macro
    usando solo los 4/5 de entrenamiento; con ellos se reentrena y se evalúa en el pliegue que quedó fuera.
    Devuelve (tabla con una fila por pliegue, predicciones fuera de pliegue, puntuaciones fuera de pliegue)."""
    ext = StratifiedKFold(n_splits=N_PLIEGUES, shuffle=True, random_state=semilla)
    filas, pred_oof, punt_oof = [], np.zeros(len(y), int), np.zeros(len(y))
    for k, (tr, va) in enumerate(ext.split(Fe, y)):
        t0 = time.perf_counter()
        rejilla = rejilla_hiper(rep, clf)
        if rejilla:
            interna = StratifiedKFold(n_splits=N_PLIEGUES_INTERNOS, shuffle=True, random_state=semilla)
            modelo = GridSearchCV(crear_modelo(rep, clf, semilla, memoria), rejilla, scoring="f1_macro",
                                  cv=interna, n_jobs=n_jobs, refit=True).fit(Fe[tr], y[tr])
            elegidos = modelo.best_params_
        else:
            modelo, elegidos = crear_modelo(rep, clf, semilla).fit(Fe[tr], y[tr]), {}
        pred, punt = modelo.predict(Fe[va]), puntuacion(modelo, Fe[va])
        pred_oof[va], punt_oof[va] = pred, punt
        filas.append({"representacion": rep, "clasificador": clf, "semilla": semilla, "pliegue": k,
                      **metricas(y[va], pred, punt), "tiempo_s": time.perf_counter() - t0,
                      "hiperparametros": str(elegidos)})
    return pd.DataFrame(filas), pred_oof, punt_oof


def elegir_hiper(Fe, y, rep, clf, semilla=0, memoria=None, n_jobs=-1):
    """Hiperparámetros para el modelo final: GridSearchCV de 5 pliegues sobre TODO train (sin test).
    Devuelve el GridSearchCV ya reentrenado con los elegidos."""
    rejilla = rejilla_hiper(rep, clf)
    if not rejilla:
        return crear_modelo(rep, clf, semilla).fit(Fe, y)
    cv = StratifiedKFold(n_splits=N_PLIEGUES, shuffle=True, random_state=semilla)
    return GridSearchCV(crear_modelo(rep, clf, semilla, memoria), rejilla, scoring="f1_macro", cv=cv,
                        n_jobs=n_jobs, refit=True).fit(Fe, y)


# ------------------------------------------------------------- Desbalance (4.4)
FRACCION_DESBALANCE = 0.10


def reducir_positivas(idx, y, frac, rng):
    """De los índices `idx`, conserva todas las normales/benignas y solo una fracción `frac` de las malignas
    (al azar con `rng`; mínimo 1). Devuelve los índices ordenados."""
    idx = np.asarray(idx)
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    n = max(1, int(round(frac * len(pos))))
    return np.sort(np.concatenate([neg, rng.choice(pos, n, replace=False)]))


def cv_desbalance(Fe, y, rep, clf, params, semilla, escenario, frac=FRACCION_DESBALANCE, memoria=None):
    """Apartado 4.4 con los hiperparámetros fijos `params` (los elegidos en train para esa combinación) salvo
    class_weight, que es lo que se compara. CV estratificada de 5 pliegues, semilla = pliegues + submuestreo.
    Escenarios:
    - 'entrenamiento': las malignas se reducen al `frac` solo en los 4/5 de entrenamiento de cada pliegue y se
      evalúa en el pliegue de validación INTACTO (prevalencia real de train, 27 %): mide qué le pasa al modelo
      cuando aprende con muy pocas malignas y luego se usa en la población original.
    - 'todo': las malignas se reducen al `frac` en todo train ANTES de partir en pliegues, así que entrenamiento y
      validación tienen la misma prevalencia baja (~3,6 %; es como lo hizo D. Álvarez en clase el 1 dic): mide
      cómo se mueven accuracy y F1 cuando la población de evaluación también está desbalanceada.
    Condiciones: original (sin reducir) y reducida, cada una sin y con class_weight='balanced'."""
    rng = np.random.default_rng(semilla)
    base = {k: v for k, v in params.items() if k != "clf__class_weight"}
    todos = np.arange(len(y))
    if escenario == "todo":
        todos = reducir_positivas(todos, y, frac, rng)
    filas = []
    ext = StratifiedKFold(n_splits=N_PLIEGUES, shuffle=True, random_state=semilla)
    for k, (tr, va) in enumerate(ext.split(todos, y[todos])):
        tr, va = todos[tr], todos[va]
        tr_red = reducir_positivas(tr, y, frac, rng) if escenario == "entrenamiento" else tr
        condiciones = [("original", tr), ("reducida", tr_red)] if escenario == "entrenamiento" else [("reducida", tr)]
        for cond, idx in condiciones:
            for cw in (None, "balanced"):
                m = crear_modelo(rep, clf, semilla, memoria, **base, clf__class_weight=cw).fit(Fe[idx], y[idx])
                diag = diagnostico_entrenamiento(m, Fe[idx], y[idx])
                filas.append({**diag, "representacion": rep, "clasificador": clf, "escenario": escenario, "semilla": semilla,
                              "pliegue": k, "condicion": cond, "class_weight": cw or "ninguno",
                              "pct_malignas_entrenamiento": 100 * y[idx].mean(),
                              "pct_malignas_evaluacion": 100 * y[va].mean(), "n_malignas_evaluacion": int(y[va].sum()),
                              **metricas(y[va], m.predict(Fe[va]), puntuacion(m, Fe[va]))})
    return pd.DataFrame(filas)


def diagnostico_entrenamiento(modelo, Fe, y):
    """Accuracy sobre los propios datos de entrenamiento y, en la SVM, el % de vectores soporte «en el límite»
    (α = C · peso de su clase). class_weight actúa multiplicando C de cada clase, así que solo cambia la solución
    si algún vector soporte toca ese límite (errores o puntos dentro del margen); si los datos de entrenamiento
    quedan separados sin tocarlo, class_weight no cambia nada."""
    r = {"acc_entrenamiento": float((modelo.predict(Fe) == y).mean()), "pct_vs_en_limite": np.nan}
    svc = modelo.named_steps.get("clf") if hasattr(modelo, "named_steps") else None
    if isinstance(svc, SVC):
        y_vs = np.asarray(y)[svc.support_]                    # clase de cada vector soporte
        pesos = svc.class_weight_[np.searchsorted(svc.classes_, y_vs)]
        r["pct_vs_en_limite"] = 100 * float(np.isclose(np.abs(svc.dual_coef_[0]), svc.C * pesos, rtol=1e-3).mean())
    return r


# ------------------------------------------------------------ Ampliaciones
def vecinos_coseno(F_consulta, F_base, k=5):
    """Índices de los k vecinos más próximos de cada consulta en F_base por distancia coseno
    (1 − cos del ángulo entre vectores) y sus distancias."""
    a = F_consulta / (np.linalg.norm(F_consulta, axis=1, keepdims=True) + 1e-12)
    b = F_base / (np.linalg.norm(F_base, axis=1, keepdims=True) + 1e-12)
    d = 1 - a @ b.T
    idx = np.argsort(d, axis=1)[:, :k]
    return idx, np.take_along_axis(d, idx, axis=1)


def media_desv(v, d=3):
    """'media ± desviación' (desviación poblacional, ddof = 0, como en el B1 y el B2)."""
    v = np.asarray(v, float)
    if np.isnan(v).all():                       # p. ej., el diagnóstico de la SVM en el Random Forest
        return "—"
    return f"{np.nanmean(v):.{d}f} ± {np.nanstd(v):.{d}f}"

# ------------------------------------------------------- Auditoría de casi gemelas
PASO_VALLE = 0.25   # anchura de los intervalos del histograma; con 0,1 y 0,2 sale el mismo recuento (comprobado en el cuaderno)


def umbral_valle(dist, paso=PASO_VALLE):
    """Umbral de «casi gemela» sacado de los datos: el mínimo del histograma de distancias al vecino más próximo
    (intervalos de `paso`) entre el pico de las casi copias (por debajo de la mitad de la mediana) y el pico principal.
    Si varios intervalos empatan en el mínimo, se toma el centro de todos ellos."""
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
