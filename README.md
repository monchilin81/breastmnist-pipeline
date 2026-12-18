# BreastMNIST · de la imagen cruda a la decisión clínica

Proyecto de laboratorio de **Procesamiento de Imagen Biomédica basado en IA** (4.º de Ingeniería Biomédica, Universidad Francisco de Vitoria, curso 2026-27).

**Grupo 4:** Lucas Lausín Suárez, Candela Bordas de la Chica y Damián Vidal Castañer.

> ¿Es seguro este sistema para la paciente que no estaba en nuestros datos?

Un único pipeline sobre BreastMNIST, de la imagen cruda a una ficha de despliegue: preprocesado, redes convolucionales, segmentación, características, generación de imágenes y validación clínica.

![Ecografías del test a 128 px con lesión maligna](docs/ecografias_gold_128px.png)

## Los datos

BreastMNIST (MedMNIST v2) son ecografías de mama en escala de grises, de 1 × 28 × 28 px, con dos clases: maligno y normal o benigno. El reparto oficial es de 546 imágenes de entrenamiento, 78 de validación y 156 de test. La clase positiva es la **maligna**, que en MedMNIST lleva la etiqueta 0, así que en todo el proyecto se invierten las etiquetas.

![Ejemplos de cada clase en entrenamiento, 28 × 28 px](resultados/B1/figuras/1_1_ejemplos.png)

Para la segmentación se usa la versión de 128 × 128 px. Los tres anotamos por separado, con Photopea, la lesión de las mismas 15 imágenes del test.

![Contornos de los tres anotadores y votos por píxel](resultados/B3/figuras/3_1_mapas_desacuerdo.png)

## Resultados principales

| Bloque | Qué se decidió | Resultado |
|---|---|---|
| B1 · Preprocesado | Sin CLAHE ni filtro de ruido | Ninguno mejora la F1 más de una desviación |
| B2 · Redes | *Fine-tuning* de `layer4` de una ResNet-18 | F1 macro en test 0,838 ± 0,011 (3 semillas), frente a 0,422 de la línea base |
| B3 · Segmentación | Contorno activo como maestro de una U-Net | Dice 0,50, frente a 0,68 de acuerdo entre anotadores |
| B4 · Características | *Embeddings* de la ResNet + SVM | F1 macro 0,793 ± 0,045 en validación cruzada |
| B5 · Generación | DCGAN sin copias del entrenamiento | Las sintéticas no mejoran la clasificación |
| B6 · Validación | Umbral 0,194, fijado en validación | Sensibilidad 0,857 en test, frágil al *speckle* |

Todas las cifras las calcula el código y están en `resultados/`.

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
| `docs/` | Imágenes de este README |
| `requirements.txt` · `entorno.txt` | Bibliotecas · versiones exactas (`pip freeze > entorno.txt`) |

## Cómo ejecutarlo

1. Crear un entorno con **Python 3.11** e instalar las versiones exactas del proyecto:
   - **macOS:** `pip install -r entorno.txt`
   - **Windows:** `pip install -r entorno_windows.txt`
   - Con uv: `uv venv -p 3.11 .venv` y después `uv pip install -r entorno.txt` (o `entorno_windows.txt`).
   - `requirements.txt` es la lista de bibliotecas sin versiones: solo por si las otras dos fallan.
2. `python 00_check_entorno.py` (todo debe salir OK).
3. Ejecutar los cuadernos (los `main`) en orden: B1 → B2 → B3 → B4 → B5 → B6. `src/`, `utils/` y `data/` solo contienen las funciones que importan. El B6 necesita el modelo fine-tuned que guarda el B2.
   El B3 usa la versión de 128 px de BreastMNIST (`size=128`, se descarga sola la primera vez) y las máscaras de `anotaciones/`. Sin ellas se ejecuta igual, pero marca como provisional lo que depende del gold.
4. Después, los cuadernos de ampliación que responden a lo pedido en la defensa (necesitan los resultados y el modelo de los seis anteriores):
   - `Ampliacion_seleccion_B3`: elección del método clásico del B3 dejando fuera cada imagen gold (*leave-one-out*) (segundos).
   - `Ampliacion_particiones`: cinco repartos nuevos al azar y cinco agrupando casi gemelas (unos 2 min).
   - `Ampliacion_prevalencia`: VPP y rellamadas a las prevalencias publicadas (segundos).
   - `Ampliacion_gradcam`: Grad-CAM de la clase predicha y su concentración sobre la lesión en las 15 gold (segundos).
   - `Ampliacion_psnr`: desviación entre imágenes de la tabla de PSNR del B1 (segundos).
   - `Figuras_memoria`: vuelve a dibujar con letra legible, con los mismos datos, tres figuras de la memoria (unos 18 min, porque reentrena las GAN del B5 para sacar sus curvas).

Nota: `resultados/B6/ficha_despliegue.md` es el primer borrador que escribe el cuaderno del B6, con la prevalencia orientativa que se dio en clase. La ficha definitiva, con las prevalencias publicadas y los repartos agrupados, es la de la sección 8 de la memoria.

## Reglas que cumple todo el código

- `fijar_semilla(0)` en la primera celda, y resultados aleatorios con 3 semillas (media ± desviación).
- Las decisiones se toman con validación, y el test se usa una sola vez, al final.
- Línea base trivial en toda tabla de modelos.
- Rutas relativas, y figuras con ejes y unidades (en píxeles, indicando la rejilla, porque BreastMNIST no trae tamaño de píxel).
- Ninguna métrica escrita a mano: todo se calcula en el código.
