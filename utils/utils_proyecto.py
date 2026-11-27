"""Utilidades comunes del Proyecto de Laboratorio.
Procesamiento de Imagen Biomédica con IA — Grado en Ingeniería Biomédica, UFV.
"""
import numpy as np
from scipy.spatial.distance import directed_hausdorff
from skimage import exposure, img_as_ubyte
 
 
# ----------------------------- Semillas ---------------------------------
def fijar_semilla(s=0):
    """Fija todas las fuentes de aleatoriedad. Llamar SIEMPRE al inicio."""
    import random
    random.seed(s); np.random.seed(s)
    try:
        import torch
        torch.manual_seed(s); torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass
 
 
# ---------------------------- Conversión --------------------------------
def a_uint8(img):
    """Normaliza a uint8 [0,255]. Necesario para OpenCV."""
    img = exposure.rescale_intensity(img.astype(np.float32), out_range=(0, 1))
    return img_as_ubyte(img)
 
 
# ------------------------ Métricas de segmentación ----------------------
def dice(a, b):
    """Coeficiente de Dice entre dos máscaras binarias."""
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else 2.0 * (a & b).sum() / s
 
 
def iou(a, b):
    """Índice de Jaccard entre dos máscaras binarias."""
    a, b = np.asarray(a).astype(bool), np.asarray(b).astype(bool)
    u = (a | b).sum()
    return 1.0 if u == 0 else (a & b).sum() / u
 
 
def hausdorff(a, b, espaciado=None):
    """Distancia de Hausdorff simétrica. Con 'espaciado', el resultado
    va en unidades físicas; sin él, en píxeles (y hay que decirlo)."""
    pa, pb = np.argwhere(a.astype(bool)), np.argwhere(b.astype(bool))
    if len(pa) == 0 or len(pb) == 0:
        return np.inf
    if espaciado is not None:
        pa = pa * np.array(espaciado); pb = pb * np.array(espaciado)
    return max(directed_hausdorff(pa, pb)[0], directed_hausdorff(pb, pa)[0])
 
 
def sensibilidad_especificidad(pred, gt):
    pred, gt = pred.astype(bool), gt.astype(bool)
    vp = (pred & gt).sum();  vn = (~pred & ~gt).sum()
    fp = (pred & ~gt).sum(); fn = (~pred & gt).sum()
    return (vp / max(vp + fn, 1), vn / max(vn + fp, 1))
 
 
def informe_segmentacion(pred, gt, espaciado=None, nombre=""):
    """Bloque de métricas estándar del proyecto. Usar SIEMPRE este."""
    sens, esp = sensibilidad_especificidad(pred, gt)
    r = dict(metodo=nombre, dice=dice(pred, gt), iou=iou(pred, gt),
             hausdorff=hausdorff(pred, gt, espaciado),
             sensibilidad=sens, especificidad=esp)
    print(f"{nombre:<18} Dice={r['dice']:.4f}  IoU={r['iou']:.4f}  "
          f"HD={r['hausdorff']:.2f}  Sens={sens:.3f}  Esp={esp:.3f}")
    return r
 
 
# --------------------- Visualización de errores -------------------------
def mapa_errores(pred, gt, imagen=None):
    """RGB: verde=verdadero positivo, rojo=falso positivo, azul=falso negativo."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    h, w = pred.shape
    out = np.zeros((h, w, 3), float)
    if imagen is not None:
        base = exposure.rescale_intensity(imagen.astype(float), out_range=(0, .5))
        out += base[..., None]
    out[pred & gt, 1] = 1.0
    out[pred & ~gt, 0] = 1.0
    out[~pred & gt, 2] = 1.0
    return np.clip(out, 0, 1)
 
 
# --------------------------- Traslación clínica -------------------------
def vpp_npv(sensibilidad, especificidad, prevalencia):
    """Valores predictivos a una prevalencia dada. Teorema de Bayes.
    La métrica que convierte un AUC en una consecuencia para el servicio."""
    vp = sensibilidad * prevalencia
    fp = (1 - especificidad) * (1 - prevalencia)
    fn = (1 - sensibilidad) * prevalencia
    vn = especificidad * (1 - prevalencia)
    return vp / (vp + fp), vn / (vn + fn)
 
 
if __name__ == "__main__":
    # Ejemplo del Bloque 6: excelentes métricas, VPP decepcionante
    vpp, npv = vpp_npv(0.95, 0.98, 0.004)
    print(f"Sens 95%, Esp 98%, prevalencia 0,4%  ->  VPP={vpp:.1%}  VPN={npv:.4%}")

