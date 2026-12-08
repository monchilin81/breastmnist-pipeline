"""Bloque 2: CNN desde cero, transfer learning y fine-tuning con ResNet-18.

Protocolo (enunciado v5, bloque 2): 3 semillas, early stopping con validación (la época con mejor
F1 macro en validación, como define el enunciado), test una sola vez por modelo, baseline trivial.
Hiperparámetros de entrenamiento del cuaderno de clase de CNN (Segunda práctica,
`convolutional_neural_networks_practice.ipynb`, celdas 22, 25 y 27): lotes de 16 (`BATCH_FINAL`),
paciencia 5 en la red desde cero (`PATIENCE_FINAL`) y 4 en transfer learning y fine-tuning (`patience=4`),
tasa 1e-3 (`LR_FINAL`) y 1e-4 en fine-tuning (`LR_FINETUNING`). El tope de 15 épocas de clase no se usa:
el enunciado v5 dice que las épocas las marca el early stopping, y el tope queda solo como red de seguridad.
Clase positiva = maligno (1), ver src/datos.py.
"""
import copy
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

IMAGENET_MEDIA = (0.485, 0.456, 0.406)
IMAGENET_DESV = (0.229, 0.224, 0.225)


def dispositivo():
    """GPU de Apple (MPS) si existe, si no CUDA, si no CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ------------------------------------------------------------------ Entradas
def tensores_cero(X01, media, desv):
    """CNN propia: (N, 28, 28) en [0, 1] → (N, 1, 28, 28) estandarizado con la media y la
    desviación de train (decisión del B1)."""
    return torch.tensor((X01 - media) / desv, dtype=torch.float32).unsqueeze(1)


def tensores_resnet(X01, tam=128):
    """ResNet-18: 28 → 128 px con interpolación bicúbica (la misma que en el B3), el canal gris
    repetido 3 veces y normalización de ImageNet, porque la red aprendió sus filtros así."""
    X = np.stack([cv2.resize(im.astype(np.float32), (tam, tam), interpolation=cv2.INTER_CUBIC) for im in X01])
    t = torch.tensor(np.clip(X, 0, 1)).unsqueeze(1).repeat(1, 3, 1, 1)
    m = torch.tensor(IMAGENET_MEDIA).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_DESV).view(1, 3, 1, 1)
    return (t - m) / s


# ------------------------------------------------------------------- Modelos
class CNNCero(nn.Module):
    """Tres bloques convolución 3×3 → BatchNorm → ReLU → max-pooling 2×2 (28 → 14 → 7 → 3 px)
    con 16, 32 y 64 filtros, y dropout 0,4: los bloques, los filtros y el dropout son los de la
    `CNNDesdeCero` del cuaderno de clase de CNN (celdas 11 y 22).
    Cambio nuestro (el enunciado pide arquitectura propia y justificada): la cabeza. La de clase, con
    entrada de 128 px, aplana un mapa de 16 × 16 × 64 y lo pasa por una capa densa de 64 entre dos
    dropout. Con nuestra entrada de 28 px el mapa final es de 3 × 3 × 64, y esa misma cabeza tendría
    37.058 parámetros (576·64 + 64 + 64·2 + 2). En su lugar se hace la media global de cada mapa
    (global average pooling), un dropout y una capa lineal a 2 clases: 130 parámetros. Con 546
    imágenes de entrenamiento, menos parámetros que ajustar dejan menos margen para memorizarlas."""

    def __init__(self, canales=(16, 32, 64), dropout=0.4):
        super().__init__()
        capas, c_in = [], 1
        for c in canales:
            capas += [nn.Conv2d(c_in, c, 3, padding=1), nn.BatchNorm2d(c), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c_in = c
        self.features = nn.Sequential(*capas)
        self.cabeza = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(c_in, 2))

    def forward(self, x):
        return self.cabeza(self.features(x))


BLOQUES_RESNET = ("layer4", "layer3", "layer2", "layer1")   # del final hacia el principio


def crear_resnet(n_bloques=0):
    """ResNet-18 preentrenada en ImageNet con una cabeza nueva de 2 clases (fc: 512 → 2).
    n_bloques = cuántos bloques residuales se descongelan, empezando por el final:
    0 = transfer learning (solo la cabeza) · 1 = fine-tuning de layer4 · 2 = layer3 y layer4 · … · 4 = todos
    (la primera convolución, conv1/bn1, queda congelada salvo con 4)."""
    m = torchvision.models.resnet18(weights="IMAGENET1K_V1")
    m.fc = nn.Linear(m.fc.in_features, 2)
    libres = ("fc.",) + tuple(f"{b}." for b in BLOQUES_RESNET[:n_bloques]) + (("conv1.", "bn1.") if n_bloques >= 4 else ())
    for nombre, p in m.named_parameters():
        p.requires_grad = nombre.startswith(libres)
    return m


def n_entrenables(modelo):
    return sum(p.numel() for p in modelo.parameters() if p.requires_grad)


def congelar_bn(modelo):
    """Las BatchNorm de la parte congelada van en modo eval(): si no, seguirían cambiando sus
    medias y varianzas con nuestras imágenes y el backbone no estaría congelado de verdad."""
    for m in modelo.modules():
        if isinstance(m, nn.BatchNorm2d) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


# ----------------------------------------------------------- Entrenamiento
def pesos_clase(y):
    """Peso de cada clase inversamente proporcional a su frecuencia en train (N / (2 · N_c)):
    con 147 malignas y 399 normales/benignas en train, los pesos son 1,86 y 0,68:
    equivocarse en una maligna cuesta unas 2,7 veces más que en una normal/benigna."""
    n = np.bincount(y, minlength=2)
    return torch.tensor(len(y) / (2 * n), dtype=torch.float32)


@torch.no_grad()
def predecir(modelo, X, disp, bs=128):
    """Probabilidades (N, 2), por lotes."""
    modelo.eval()
    out = [F.softmax(modelo(X[i:i + bs].to(disp)), 1).cpu() for i in range(0, len(X), bs)]
    return torch.cat(out).numpy()


def entrenar(modelo, Xtr, ytr, Xva, yva, lr, epocas_max, paciencia, disp, bs=16, volteo=True, criterio="f1"):
    """Adam + entropía cruzada con pesos de clase. Al final de cada época se mide la pérdida y la
    F1 macro en validación. Early stopping como lo define el enunciado v5 (bloque 2, conceptos
    clave): se guarda la época con MEJOR F1 macro en validación y se para tras `paciencia` épocas
    sin mejorarla. Con 78 imágenes de validación la F1 toma pocos valores distintos y los empates
    son frecuentes: en un empate se queda la época con menor pérdida de validación (regla nuestra,
    la pérdida es continua y desempata).
    Con criterio="perdida", el early stopping del cuaderno de clase (celda 9, y `EarlyStopping(monitor=
    "val_loss", restore_best_weights=True)` en Keras): se guarda la época con MENOR pérdida de validación y
    solo cuenta como mejora si baja más de 1e-4 (el `min_delta` de clase). Se usa como comprobación.
    Aumento de datos: volteo horizontal al azar (no vertical: en ecografía la profundidad va de arriba
    abajo y la sombra cae por debajo)."""
    assert criterio in ("f1", "perdida")
    modelo = modelo.to(disp)
    w = pesos_clase(ytr).to(disp)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.Adam([p for p in modelo.parameters() if p.requires_grad], lr=lr)
    Xtr_d, ytr_d = Xtr.to(disp), torch.tensor(ytr).to(disp)
    yva_t = torch.tensor(yva)
    hist = {"loss_tr": [], "loss_va": [], "f1_va": []}
    mejor, mejor_estado, mejor_ep, sin_mejora = (-np.inf, np.inf), None, 0, 0   # (F1, pérdida)
    t0 = time.time()
    for ep in range(epocas_max):
        modelo.train(); congelar_bn(modelo)
        perm = torch.randperm(len(ytr_d), device="cpu").to(disp)
        perdidas = []
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb, yb = Xtr_d[idx], ytr_d[idx]
            if volteo:
                girar = torch.rand(len(xb), device=disp) < 0.5
                xb = torch.where(girar.view(-1, 1, 1, 1), xb.flip(3), xb)
            opt.zero_grad()
            loss = crit(modelo(xb), yb)
            loss.backward(); opt.step()
            perdidas.append(loss.item() * len(xb))
        p_va = predecir(modelo, Xva, disp)
        loss_va = F.nll_loss(torch.log(torch.tensor(p_va) + 1e-8), yva_t, weight=w.cpu()).item()
        hist["loss_tr"].append(sum(perdidas) / len(ytr_d)); hist["loss_va"].append(loss_va)
        f1_va = f1_score(yva, p_va.argmax(1), average="macro")
        hist["f1_va"].append(f1_va)
        if criterio == "f1":
            mejora = f1_va > mejor[0] or (f1_va == mejor[0] and loss_va < mejor[1])
        else:
            mejora = loss_va < mejor[1] - 1e-4
        if mejora:
            mejor, mejor_estado, mejor_ep, sin_mejora = (f1_va, loss_va), copy.deepcopy(modelo.state_dict()), ep, 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break
    modelo.load_state_dict(mejor_estado)
    return modelo, hist, time.time() - t0, mejor_ep


# ------------------------------------------------------------------ Métricas
def metricas(y, pred):
    """Accuracy, F1 macro y F1 de cada clase (1 = maligno, 0 = normal/benigno)."""
    f1c = f1_score(y, pred, average=None, labels=[0, 1], zero_division=0)
    return {"acc": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro", zero_division=0),
            "f1_maligno": f1c[1], "f1_benigno": f1c[0]}


def matriz_confusion(y, pred):
    return confusion_matrix(y, pred, labels=[0, 1])
