# BreastMNIST · de la imagen cruda a la decisión clínica

Proyecto de laboratorio de **Procesamiento de Imagen Biomédica basado en IA** (4.º Ingeniería Biomédica, UFV, curso 2026-27).
**Grupo 4:** Lucas Lausín Suárez, Candela Bordas de la Chica y Damián Vidal Castañer.

Pipeline completo sobre BreastMNIST (MedMNIST v2: ecografía de mama, 1×28×28, binaria; train 546 · val 78 · test 156).
Clase positiva = **maligno** (etiqueta 0 en MedMNIST → se invierten las etiquetas).

## Estructura

| Carpeta / archivo | Qué contiene |
|---|---|
| `00_check_entorno.py` | Comprueba el entorno y descarga BreastMNIST y los pesos de ResNet-18 |
| `utils/utils_proyecto.py` | Módulo común obligatorio (Anexo I): semillas, métricas de segmentación, mapa de errores, VPP |
| `src/` | Funciones del proyecto en `.py`, que importan los cuadernos |
| `data/` | Cargadores de datos. Los datos descargados no se suben |
| `notebooks/` | Un cuaderno por bloque (`B1_…` a `B6_…`): son los **6 `main` del proyecto**, uno por bloque, y lo único que se ejecuta. Cada uno lo edita solo su responsable |
| `anotaciones/imagenes_gold/` | Las 15 imágenes gold del B3: `img_<i>.png`, 128 × 128 px, i = índice del split de test (lista en `src/gold.py`) |
| `anotaciones/A`, `B`, `C` | Máscaras de las 15 imágenes gold de cada anotador (`img_<i>.png`, 128 × 128, PNG 0/255), más `tiempos.csv` y `dudas.md` (Anexo II) |
| `resultados/` | Tablas y figuras que se citan en la memoria |
| `requirements.txt` · `entorno.txt` | Bibliotecas · versiones exactas (`pip freeze > entorno.txt`) |

## Cómo ejecutarlo

1. Crear un entorno con **Python 3.11** e instalar las versiones exactas del proyecto:
   - **macOS:** `pip install -r entorno.txt`
   - **Windows:** `pip install -r entorno_windows.txt`
   - Con uv: `uv venv -p 3.11 .venv` y después `uv pip install -r entorno.txt` (o `entorno_windows.txt`).
   - `requirements.txt` es la lista de bibliotecas sin versiones: solo por si las otras dos fallan.
2. `python 00_check_entorno.py` (todo debe salir OK).
3. Ejecutar los cuadernos (los `main`) en orden: B1 → B2 → B3 → B4 → B5 → B6. `src/`, `utils/` y `data/` solo contienen las funciones que importan. El B6 necesita el modelo fine-tuned que guarda el B2.
   El B3 usa la versión de 128 px de BreastMNIST (`size=128`, se descarga sola la primera vez) y las máscaras de `anotaciones/`; sin ellas se ejecuta igual, pero marca como provisional lo que depende del gold.

## Reglas que cumple todo el código

- `fijar_semilla(0)` en la primera celda; resultados aleatorios con 3 semillas (media ± desviación).
- Las decisiones se toman con validación; el test se usa una sola vez, al final.
- Línea base trivial en toda tabla de modelos.
- Rutas relativas; figuras con ejes y unidades (en píxeles, indicando la rejilla, porque BreastMNIST no trae tamaño de píxel).
- Ninguna métrica escrita a mano: todo se calcula en el código.
