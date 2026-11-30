# 00_check_entorno.py — Anexo V del enunciado (v2, actualizado con la v5), con el dataset del Grupo 4.
# Cambio respecto al Anexo: se quita la comprobación de cells3d porque el
# volumen ya no forma parte del proyecto (anuncio de D. Álvarez en Canvas, 26 nov 2026).
import importlib, sys
DATASET = "BreastMNIST"

print("Python", sys.version.split()[0])
for m in ["numpy", "scipy", "matplotlib", "skimage", "sklearn", "cv2",
          "torch", "torchvision", "medmnist", "pywt"]:
    try:
        mod = importlib.import_module(m)
        print(f"  OK  {m:<12} {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"  ERROR {m:<10} {e}")

import cv2; cv2.SIFT_create(); print("  OK  SIFT disponible")

import medmnist
clase = getattr(medmnist, DATASET)
for split in ["train", "val", "test"]:
    ds = clase(split=split, download=True)
    print(f"  OK  {DATASET} {split:<5} {ds.imgs.shape}")
clase(split="test", size=128, download=True); print("  OK  versión 128 px (Bloque 3)")
clase(split="train", size=128, download=True); print("  OK  versión 128 px, train (silver del Bloque 3)")

import torch, torchvision
torchvision.models.resnet18(weights="IMAGENET1K_V1")
print("  OK  pesos ResNet-18 descargados | CUDA:", torch.cuda.is_available(),
      "| MPS (Mac):", torch.backends.mps.is_available())

sys.path.insert(0, ".")
from utils.utils_proyecto import vpp_npv
print("  OK  utils_proyecto importado")
