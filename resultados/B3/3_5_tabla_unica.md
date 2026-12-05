# Tabla 3.5 — Segmentación de la lesión en las 15 imágenes gold (BreastMNIST, Grupo 4)

Referencia: consenso 2 de 3 anotadores. Media ± desviación entre imágenes. Distancias en píxeles de la rejilla de 128 × 128 (BreastMNIST no trae tamaño de píxel). Imágenes gold: índices del test [0, 6, 7, 10, 11, 13, 15, 20, 23, 24, 26, 35, 38, 40, 42].

| Segmentación | Dice | IoU | Hausdorff (px, rejilla 128) | HD95 (px, rejilla 128) | Sensibilidad | Especificidad | Máscaras vacías (HD = inf, no se promedia) | Desv. Dice entre semillas | Nota |
|---|---|---|---|---|---|---|---|---|---|
| Interobservador (humano): pares A-B, A-C, B-C | 0.682 ± 0.186 | 0.545 ± 0.201 | 28.6 ± 15.6 | 24.3 ± 14.4 | 0.591 ± 0.224 | 0.974 ± 0.034 | 0 |  | 45 comparaciones (3 pares × 15) |
| Línea base trivial: círculo fijo de radio 40 px en el centro | 0.486 ± 0.197 | 0.343 ± 0.169 | 35.4 ± 14.7 | 34.5 ± 13.9 | 0.657 ± 0.224 | 0.780 ± 0.058 | 0 |  | no mira la imagen |
| Otsu | 0.394 ± 0.181 | 0.262 ± 0.147 | 65.1 ± 21.5 | 58.6 ± 20.5 | 0.803 ± 0.233 | 0.501 ± 0.125 | 0 |  | sigma=1.0 |
| Watershed (marcadores por distancia) | 0.450 ± 0.250 | 0.324 ± 0.213 | 52.8 ± 24.0 | 48.4 ± 23.6 | 0.587 ± 0.290 | 0.735 ± 0.207 | 0 |  | distancia_min=15 |
| Snake (contorno activo) | 0.500 ± 0.216 | 0.360 ± 0.192 | 35.3 ± 14.0 | 33.0 ± 13.6 | 0.598 ± 0.219 | 0.832 ± 0.069 | 0 |  | inicio=centro40, iteraciones=100 · MEJOR CLÁSICO (maestro del silver) |
| k-means | 0.387 ± 0.180 | 0.256 ± 0.145 | 65.1 ± 21.6 | 59.3 ± 20.6 | 0.785 ± 0.236 | 0.502 ± 0.128 | 0 |  | k=2 |
| U-Net (silver de Snake (contorno activo)) | 0.500 ± 0.225 | 0.363 ± 0.198 | 34.8 ± 15.1 | 32.5 ± 14.5 | 0.604 ± 0.235 | 0.828 ± 0.068 | 0 | 0.004 | 3 semillas |
| U-Net + morfología |  |  |  |  |  |  |  |  | ninguna apertura/cierre mejora con claridad (ver 3.4) |
| Ampliación: Snake (contorno activo) con compensación de profundidad | 0.494 ± 0.225 | 0.356 ± 0.195 | 35.0 ± 14.0 | 32.6 ± 13.9 | 0.601 ± 0.243 | 0.826 ± 0.067 | 0 |  | ¿mejora clara? no |
| Ampliación: top-hat + umbral + relleno | 0.550 ± 0.305 | 0.437 ± 0.281 | 37.0 ± 18.9 | 32.6 ± 17.9 | 0.533 ± 0.333 | 0.957 ± 0.049 | 0 |  | radio=30, factor=1.0 |
