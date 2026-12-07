"""Bloque 5, parte A: DCGAN sobre la clase maligna, memorización y aumento clásico.

Enunciado v5, Bloque 5:
- 5.A.1 DCGAN sobre una clase del dataset, preferiblemente la minoritaria → aquí, maligno (147 imágenes de train).
- 5.A.2 Rejilla de muestras y curvas de D(x) y D(G(z)) con el diagnóstico del régimen de entrenamiento.
- 5.A.3 Memorización: vecino más cercano en el entrenamiento, frente a la referencia real → real.
- 5.A.4 Prueba de utilidad (en el cuaderno): base / aumento clásico / aumento sintético con el mismo N.

Todo a 28 × 28 px: es la resolución con la que trabaja el clasificador del B4 (R3 recibe la imagen de 28 px y la
interpola a 224), y es la que el enunciado da como referencia para una DCGAN («a 28×28 suelen bastar entre 30 y 100
épocas»). Las imágenes van en [−1, 1] dentro de la GAN, porque la salida del generador es una tanh.
"""
import time

import numpy as np
import torch
import torch.nn as nn
from scipy import ndimage as ndi

Z_DIM = 64          # tamaño del vector de ruido z (el del seminario 2 y el del ejemplo de malaria)


class Generador(nn.Module):
    """z (64) → 128 × 7 × 7 → 64 × 14 × 14 → 1 × 28 × 28, salida tanh en [−1, 1].
    ConvTranspose2d con núcleo 4, paso 2 y relleno 1 duplica el tamaño (7 → 14 → 28)."""

    def __init__(self, z_dim=Z_DIM):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(z_dim, 128 * 7 * 7), nn.BatchNorm1d(128 * 7 * 7), nn.ReLU(True))
        self.net = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.BatchNorm2d(64), nn.ReLU(True),
            nn.ConvTranspose2d(64, 1, 4, 2, 1), nn.Tanh())

    def forward(self, z):
        return self.net(self.fc(z).view(-1, 128, 7, 7))


class Discriminador(nn.Module):
    """1 × 28 × 28 → 64 × 14 × 14 → 128 × 7 × 7 → 1 logit («real»). LeakyReLU(0,2) y sin BatchNorm en la
    primera capa, como recomienda la DCGAN original (Radford et al., 2016)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 64, 4, 2, 1), nn.LeakyReLU(0.2, True),
            nn.Conv2d(64, 128, 4, 2, 1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2, True),
            nn.Flatten(), nn.Linear(128 * 7 * 7, 1))

    def forward(self, x):
        return self.net(x)


def a_tanh(X01):
    """(N, 28, 28) en [0, 1] → tensor (N, 1, 28, 28) en [−1, 1]."""
    return torch.tensor(np.asarray(X01, np.float32)).unsqueeze(1).mul(2).sub(1)


def entrenar_dcgan(X01, disp, semilla=0, iteraciones=3000, bs=64, lr_g=2e-4, lr_d=2e-4, suavizado=0.9,
                   cada=50, n_fijo=64, guardar_en=None):
    """Entrena una DCGAN con las imágenes X01 (N, 28, 28) en [0, 1].
    - 3.000 iteraciones y lotes de 64: los del cuaderno del seminario 2 (`ITERS, BATCH = 3000, 64`).
    - Adam con β1 = 0,5 y lr = 2·10⁻⁴: los valores de la DCGAN original (y los del seminario 2).
    - Label smoothing: las reales valen `suavizado` (0,9) en vez de 1 para que el discriminador no se confíe
      (lo sugiere el enunciado si la GAN colapsa o no aprende).
    - Cada iteración, dos pasos: primero D (reales → 0,9, sintéticas → 0) y luego G (que D diga «real»).
    - Se cuenta en iteraciones, no en épocas: con 147 imágenes y lotes de 64, una época son poco más de 2 lotes.
    `guardar_en`: iteraciones en las que se guardan las muestras del ruido fijo (para ver la evolución y medir
    la memorización a lo largo del entrenamiento). Por defecto, 10 puntos repartidos.
    Devuelve (G, historial cada `cada` iteraciones, {iteración: muestras del ruido fijo}, segundos)."""
    if guardar_en is None:
        guardar_en = [int(iteraciones * k / 10) for k in range(1, 11)]
    torch.manual_seed(semilla)
    np.random.seed(semilla)
    X = a_tanh(X01)
    G, D = Generador().to(disp), Discriminador().to(disp)
    opt_g = torch.optim.Adam(G.parameters(), lr=lr_g, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), lr=lr_d, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    gen = torch.Generator().manual_seed(semilla)
    z_fijo = torch.randn(n_fijo, Z_DIM, generator=gen).to(disp)
    hist = {"iteracion": [], "Dx": [], "DGz": [], "loss_d": [], "loss_g": []}
    acum = {k: [] for k in ("Dx", "DGz", "loss_d", "loss_g")}
    instantaneas = {}
    t0 = time.time()
    for it in range(1, iteraciones + 1):
        idx = torch.randint(0, len(X), (bs,), generator=gen)
        real = X[idx].to(disp)
        z = torch.randn(bs, Z_DIM, generator=gen).to(disp)
        falsa = G(z)
        # 1) Discriminador: reales → suavizado, sintéticas → 0 (detach: aquí no se toca G)
        o_r, o_f = D(real), D(falsa.detach())
        loss_d = bce(o_r, torch.full_like(o_r, suavizado)) + bce(o_f, torch.zeros_like(o_f))
        opt_d.zero_grad()
        loss_d.backward()
        opt_d.step()
        # 2) Generador: que D diga «real» a las sintéticas
        o_f2 = D(falsa)
        loss_g = bce(o_f2, torch.ones_like(o_f2))
        opt_g.zero_grad()
        loss_g.backward()
        opt_g.step()
        acum["Dx"].append(torch.sigmoid(o_r).mean().item())
        acum["DGz"].append(torch.sigmoid(o_f).mean().item())
        acum["loss_d"].append(loss_d.item())
        acum["loss_g"].append(loss_g.item())
        if it % cada == 0:
            hist["iteracion"].append(it)
            for k in acum:
                hist[k].append(float(np.mean(acum[k])))
                acum[k] = []
        if it in guardar_en:
            instantaneas[it] = muestrear_con(G, z_fijo)
    return G.eval(), hist, instantaneas, time.time() - t0


@torch.no_grad()
def muestrear_con(G, z):
    G.eval()
    x = G(z).squeeze(1).cpu().numpy()
    G.train()
    return np.clip((x + 1) / 2, 0, 1).astype(np.float32)


@torch.no_grad()
def muestrear(G, n, disp, semilla=0):
    """n imágenes sintéticas (n, 28, 28) en [0, 1], con un ruido z reproducible."""
    gen = torch.Generator().manual_seed(semilla)
    z = torch.randn(n, Z_DIM, generator=gen).to(disp)
    G.eval()
    return np.clip((G(z).squeeze(1).cpu().numpy() + 1) / 2, 0, 1).astype(np.float32)


def diagnostico(dx, dgz):
    """Régimen del entrenamiento a partir de los valores finales de D(x) y D(G(z)). El enunciado da dos estados de
    referencia: D(x) ≈ 1 y D(G(z)) ≈ 0 = gana el discriminador, y los dos hacia 0,5 = equilibrio. Para no fijar
    umbrales nuestros, se asigna el estado más cercano (distancia euclídea del punto (D(x), D(G(z))) a (1, 0) y a
    (0,5; 0,5))."""
    d_gana = np.hypot(dx - 1, dgz - 0)
    d_equi = np.hypot(dx - 0.5, dgz - 0.5)
    return "gana el discriminador" if d_gana < d_equi else "más cerca del equilibrio"


# ------------------------------------------------------------------ Memorización
def vecino_mas_cercano(A, B, excluir_identica=False):
    """Para cada imagen de A, distancia euclídea (en intensidades de [0, 1], sobre los 784 píxeles) a la más
    parecida de B y su índice. excluir_identica=True cuando A y B son el mismo conjunto (referencia train → train:
    no vale compararse consigo misma)."""
    a = np.asarray(A, np.float64).reshape(len(A), -1)
    b = np.asarray(B, np.float64).reshape(len(B), -1)
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None, :] - 2 * a @ b.T
    d = np.sqrt(np.clip(d2, 0, None))
    if excluir_identica:
        np.fill_diagonal(d, np.inf)
    return d.min(1), d.argmin(1)


def diversidad(X, n_max=300, semilla=0):
    """Distancia euclídea media entre pares distintos de imágenes del conjunto (en [0, 1]). Mide la variedad:
    si un generador colapsa (siempre la misma imagen), sus muestras están mucho más cerca entre sí que las reales."""
    X = np.asarray(X, np.float64).reshape(len(X), -1)
    if len(X) > n_max:
        X = X[np.random.default_rng(semilla).choice(len(X), n_max, replace=False)]
    d2 = (X ** 2).sum(1)[:, None] + (X ** 2).sum(1)[None, :] - 2 * X @ X.T
    d = np.sqrt(np.clip(d2, 0, None))
    return float(d[np.triu_indices(len(X), 1)].mean())


# --------------------------------------------------------------- Aumento clásico
def aumento_clasico(X01, n, semilla=0, max_grados=10, max_desp=2):
    """n imágenes nuevas a partir de X01 (en [0, 1]) con transformaciones geométricas que tienen sentido en una
    ecografía de mama:
    - volteo horizontal con probabilidad 0,5 (izquierda y derecha no tienen significado en el corte);
    - rotación pequeña, uniforme en ±`max_grados` (la sonda no siempre está igual de recta);
    - desplazamiento de hasta ±`max_desp` px en cada eje.
    No se usa volteo vertical ni rotaciones de 90°: en ecografía la piel está arriba y la profundidad (con su
    atenuación y su sombra acústica) va hacia abajo, así que una imagen boca abajo no es una ecografía posible.
    Los bordes que quedan vacíos al rotar o desplazar se rellenan con el valor más cercano (mode='nearest')."""
    rng = np.random.default_rng(semilla)
    base = rng.choice(len(X01), n, replace=n > len(X01))
    out = []
    for i in base:
        im = X01[i]
        if rng.random() < 0.5:
            im = im[:, ::-1]
        im = ndi.rotate(im, rng.uniform(-max_grados, max_grados), reshape=False, order=1, mode="nearest")
        im = ndi.shift(im, rng.integers(-max_desp, max_desp + 1, size=2), order=0, mode="nearest")
        out.append(np.clip(im, 0, 1))
    return np.stack(out).astype(np.float32), base
