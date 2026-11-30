# Obsoleto: gold de validación (29 nov)

Estas 15 imágenes (`gold_01.png` … `gold_15.png`) eran 15 malignas de **validación** elegidas al azar
(semilla 0) y ampliadas de 28 a 128 px con interpolación bicúbica. **No se anotan.**

El enunciado v5 (Bloque 3 y Anexo II) cambia las gold: 15 imágenes del split de **test** en la
versión de 128 px de MedMNIST (`size=128`), guardadas como `img_<i>.png` (i = índice del test).
Las nuevas se generan con `notebooks/B3_segmentacion.ipynb` en `anotaciones/imagenes_gold/`
y las máscaras van en `anotaciones/<A|B|C>/img_<i>.png`.

Se guardan aquí, sin borrar, solo como registro. Ninguna máscara se llegó a dibujar sobre ellas.
