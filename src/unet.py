"""Bloque 3.3: U-Net entrenada con máscaras «silver» (las del mejor método clásico).

Protocolo como en el B2: 3 semillas, early stopping con un conjunto de control (silver, nunca
gold), quedarse con los pesos de la mejor época. Las 15 gold solo se usan para evaluar.
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def tensores(X01, media, desv):
    """(N, 128, 128) en [0, 1] → (N, 1, 128, 128) estandarizado con la media y la desviación de
    train del B1 (la misma normalización en todos los bloques)."""
    return torch.tensor((X01 - media) / desv, dtype=torch.float32).unsqueeze(1)


def tensores_mascara(M):
    return torch.tensor(np.asarray(M, np.float32)).unsqueeze(1)


class _Doble(nn.Sequential):
    """Dos convoluciones 3×3 → BatchNorm → ReLU (el bloque básico de la U-Net)."""

    def __init__(self, c_in, c_out):
        super().__init__(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
                         nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class UNet(nn.Module):
    """U-Net (Ronneberger et al., 2015) pequeña, escrita por nosotros.
    Codificador: 4 niveles con 16, 32, 64 y 128 filtros y max-pooling 2×2 (128 → 64 → 32 → 16 → 8 px);
    cuello de 256 filtros; decodificador simétrico con convolución transpuesta 2×2 y concatenación
    de la salida del mismo nivel del codificador (las «conexiones de salto», que devuelven el detalle
    fino del borde que se pierde al reducir). Salida: 1 canal de logits (lesión / fondo).
    Se usa una red pequeña (≈ 1,9 M de parámetros) porque solo hay 450 imágenes de entrenamiento (silver)."""

    def __init__(self, base=16, niveles=4):
        super().__init__()
        canales = [base * 2 ** i for i in range(niveles)]
        self.bajada = nn.ModuleList()
        c_in = 1
        for c in canales:
            self.bajada.append(_Doble(c_in, c)); c_in = c
        self.cuello = _Doble(c_in, c_in * 2)
        self.subida_t = nn.ModuleList()
        self.subida = nn.ModuleList()
        c_in = c_in * 2
        for c in reversed(canales):
            self.subida_t.append(nn.ConvTranspose2d(c_in, c, 2, stride=2))
            self.subida.append(_Doble(2 * c, c)); c_in = c
        self.salida = nn.Conv2d(c_in, 1, 1)

    def forward(self, x):
        saltos = []
        for b in self.bajada:
            x = b(x); saltos.append(x); x = F.max_pool2d(x, 2)
        x = self.cuello(x)
        for t, b, s in zip(self.subida_t, self.subida, reversed(saltos)):
            x = b(torch.cat([t(x), s], dim=1))
        return self.salida(x)


def n_parametros(modelo):
    return sum(p.numel() for p in modelo.parameters())


def perdida_dice(logits, objetivo, eps=1.0):
    """1 − Dice «suave» (con probabilidades en vez de 0/1), media del lote."""
    p = torch.sigmoid(logits)
    inter = (p * objetivo).sum(dim=(1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum(dim=(1, 2, 3)) + objetivo.sum(dim=(1, 2, 3)) + eps)).mean()


def perdida(logits, objetivo):
    """Entropía cruzada binaria + Dice. Lara: no usar la entropía cruzada sola, porque la lesión
    ocupa una parte pequeña de la imagen y la red aprendería a decir «fondo» en todo; el término
    de Dice mide directamente el solape con la máscara."""
    return F.binary_cross_entropy_with_logits(logits, objetivo) + perdida_dice(logits, objetivo)


@torch.no_grad()
def predecir(modelo, X, disp, bs=32):
    """Probabilidad de lesión por píxel, (N, 128, 128)."""
    modelo.eval()
    out = [torch.sigmoid(modelo(X[i:i + bs].to(disp))).cpu() for i in range(0, len(X), bs)]
    return torch.cat(out)[:, 0].numpy()


def dice_binario(P, M, umbral=0.5):
    """Dice medio entre las predicciones umbralizadas y las máscaras (por imagen)."""
    p, m = P >= umbral, np.asarray(M, bool)
    s = p.sum(axis=(1, 2)) + m.sum(axis=(1, 2))
    d = np.where(s == 0, 1.0, 2 * (p & m).sum(axis=(1, 2)) / np.maximum(s, 1))
    return float(d.mean())


def entrenar(modelo, Xtr, Mtr, Xct, Mct, disp, lr=1e-3, epocas_max=100, paciencia=5, bs=16, volteo=True):
    """Adam + (BCE + Dice). Al final de cada época se mide la pérdida y el Dice en el conjunto de
    control (máscaras silver que no se usan para entrenar); se guarda la época con MENOR pérdida de
    control y se para tras `paciencia` épocas sin mejorar (early stopping, como en el B2; paciencia 5, la de la CNN
    del cuaderno de clase).
    Aumento de datos: volteo horizontal al azar (no vertical: en ecografía arriba es la piel y la
    sombra acústica cae hacia abajo)."""
    modelo = modelo.to(disp)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr)
    Xtr_d, Mtr_d, Xct_d, Mct_d = Xtr.to(disp), Mtr.to(disp), Xct.to(disp), Mct.to(disp)
    hist = {"loss_tr": [], "loss_ct": [], "dice_ct": []}
    mejor, mejor_estado, mejor_ep, sin_mejora = np.inf, None, 0, 0
    t0 = time.time()
    for ep in range(epocas_max):
        modelo.train()
        perm = torch.randperm(len(Xtr_d)).to(disp)
        acum = 0.0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            xb, mb = Xtr_d[idx], Mtr_d[idx]
            if volteo:
                g = (torch.rand(len(xb), device=disp) < 0.5).view(-1, 1, 1, 1)
                xb, mb = torch.where(g, xb.flip(3), xb), torch.where(g, mb.flip(3), mb)
            opt.zero_grad()
            loss = perdida(modelo(xb), mb)
            loss.backward(); opt.step()
            acum += loss.item() * len(xb)
        modelo.eval()
        with torch.no_grad():
            logits = torch.cat([modelo(Xct_d[i:i + 32]) for i in range(0, len(Xct_d), 32)])
            loss_ct = perdida(logits, Mct_d).item()
        P = torch.sigmoid(logits)[:, 0].cpu().numpy()
        hist["loss_tr"].append(acum / len(Xtr_d)); hist["loss_ct"].append(loss_ct)
        hist["dice_ct"].append(dice_binario(P, Mct[:, 0].numpy()))
        if loss_ct < mejor:
            mejor, mejor_estado, mejor_ep, sin_mejora = loss_ct, copy.deepcopy(modelo.state_dict()), ep, 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break
    modelo.load_state_dict(mejor_estado)
    return modelo, hist, time.time() - t0, mejor_ep
