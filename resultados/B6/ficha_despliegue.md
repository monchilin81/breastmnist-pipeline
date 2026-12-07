# Ficha de despliegue — Grupo 4 · BreastMNIST

## 1. Identificación
- Nombre del sistema: clasificador de malignidad en ecografía de mama (ResNet-18 fine-tuned) · Versión: 1 (proyecto)
- Grupo / autores: Grupo 4 — Lucas Lausín Suárez, Candela Bordas de la Chica, Damián Vidal Castañer
- Fecha: diciembre de 2026 · Commit / hash del código: rama `bloque6`, a partir de 9cd578c (se actualiza con el commit del B6)

## 2. Uso previsto
- 2.1 Qué hace: da la probabilidad de que una ecografía de mama de 28 × 28 px muestre una lesión maligna.
- 2.2 Qué NO hace: no localiza ni mide la lesión, no distingue normal de benigno, no sustituye a la biopsia ni al radiólogo, no se ha probado en imágenes de otros equipos ni centros.
- 2.3 Usuario previsto: radiólogo o especialista en imagen de mama.
- 2.4 Momento del flujo: segunda lectura de ecografías ya adquiridas, antes del informe.
- 2.5 Apoyo a la decisión, nunca autónomo: el radiólogo lee primero la imagen y decide siempre. Riesgo de este uso: sesgo de automatización (fiarse de más de la marca) y fatiga de alarma, porque con el umbral clínico la mayoría de las marcas serían falsas alarmas (sección 6, L4).

## 3. Datos de entrenamiento
- Fuente: BreastMNIST (MedMNIST v2), derivado de un conjunto público de 780 ecografías · Nº de imágenes: 546 de entrenamiento (147 malignas), 78 de validación y 156 de test · Nº de sujetos: no consta
- Nº de centros y equipos: no consta en BreastMNIST
- Distribución demográfica conocida: ninguna en el archivo
- Metadatos NO disponibles (y que harían falta): identificador de paciente, edad, densidad mamaria, equipo, centro, histología
- Partición: por imagen (la oficial de MedMNIST). Hay 54 imágenes de test con una casi gemela en train (6.3)

## 4. Rendimiento
- Métrica primaria: F1 macro en test, umbral 0,5: 0,851 (modelo desplegado, semilla 0; 0,838 ± 0,011 con 3 semillas en el B2)
- Con el umbral clínico (0,113, fijado en validación para priorizar no dejar escapar cánceres): sensibilidad 0,857 (IC 95 % 0,72–0,93), especificidad 0,737
- Condición: test oficial (156 imágenes, 42 malignas), evaluado una vez. Umbral elegido con las 78 de validación
- Prevalencia del dataset: 26,9% · Prevalencia real estimada: 6–7 por 1000 mujeres cribadas (cifra de clase), y 4,67 por 1000 como comparación (media española 2023)
- VPP a la prevalencia real: 1,9%–2,2% · VPN 0,9988 (comparación 2023: fuente, informe ADSP Murcia 2026 con datos de la Red de Programas de Cribado de Cáncer)
- Rendimiento por subgrupo: imposible, porque BreastMNIST no trae metadatos (6.3)

## 5. Robustez (6.2)
- Degradación a la que es más frágil: resolución y desenfoque
- Caída de F1 con esa degradación: de 0,851 a 0,212 (con resolución a 5 px de lado)
- Nivel de degradación a partir del cual NO debe usarse: resolución desde 26 px de lado (último nivel aceptable: 28 px de lado) y desenfoque desde σ = 0,5 px (último nivel aceptable: σ = 0,25 px) (primer nivel con caída de F1 > 0,05)
- Ruido: el límite está entre σ = 0,01 y σ = 0,015, es decir, 1,0 a 1,5 veces el ruido real medido en el B1 (σ ≈ 0,010)

## 6. Limitaciones conocidas (medidas por el grupo)
- L1: frágil frente a resolución y desenfoque: F1 de 0,851 a 0,212. En ese nivel llama maligna al 100% de las imágenes (sin degradar, al 26%). Con las otras dos semillas la caída máxima con esa degradación es 0,575 y 0,288: la robustez depende del modelo concreto. Evidencia: B6, figuras 6_2_curvas_degradacion y 6_2_tres_modelos.
- L2: la partición es por imagen y 54 de las 156 imágenes del test tienen una casi gemela en train, así que no podemos asegurar que el test mida pacientes nuevos. F1 macro con casi gemela frente a sin ella: 0,816 frente a 0,861 con el umbral 0,5, y 0,852 frente a 0,689 con el clínico: la diferencia cambia de signo según el umbral, así que no es concluyente. Con solo 9 malignas en ese grupo, es orientativo. Evidencia: B4 (auditoría de casi duplicados) y B6, tabla 6_3.
- L3: con el umbral fijado en validación (sensibilidad 0,90), en test se quedan 6 malignas sin detectar de 42 (sensibilidad 0,86). Evidencia: B6, tabla 6_4_umbrales.
- L4: no cumple a la vez alta sensibilidad y pocas rellamadas. Si el modelo decidiera solo, a 6 por 1000 rellamaría por falsa alarma al 26 % de las mujeres cribadas, frente al 3 % que se exige a un cribado de calidad, y el VPP sería del 1,9%. Con el umbral que busca el 3 % (especificidad ≥ 0,97 en validación) las falsas rellamadas bajan al 7 % en test, pero se escapan 11 malignas de 42 en vez de 6. Por eso solo puede usarse como apoyo al radiólogo. Evidencia: B6, tablas 6_4_umbrales y 6_4_vpp_prevalencia.
- Qué haría falta para corregirlas (fuera del alcance de un proyecto de clase): un modelo mejor, entrenado con imágenes a su resolución original y no a 28 px (L1), con más datos, identificador de paciente y varios centros y equipos (L2 y L4), y validado de forma prospectiva en el hospital antes de usarlo.

## 7. Riesgos clínicos
- Falso negativo: un cáncer sin detectar, retraso diagnóstico y peor pronóstico.
- Falso positivo: ansiedad, más pruebas y biopsias innecesarias.
- Más grave en este uso: el falso negativo. El umbral se ajustó en consecuencia (el más alto con sensibilidad ≥ 0,90 en validación), a costa de más falsos positivos, que el radiólogo filtra.

## 8. Privacidad y cumplimiento (6.6)
- Base jurídica: en el proyecto, datos públicos ya anonimizados por su autor (licencia CC BY 4.0). En un hospital: art. 9.2.h del RGPD (diagnóstico y asistencia sanitaria). Para investigación: art. 9.2.j, con las garantías de la disposición adicional 17.ª de la LOPDGDD.
- ¿Anonimizado o seudonimizado? Lo tratamos como anonimizado, porque no tenemos identificadores ni forma de reidentificar. No lo podemos verificar nosotros.
- Datos sintéticos generados (B5): ¿verificada la memorización? Sí
- Distancia mínima al vecino más cercano: 1,97–2,26 (3 semillas, frente a 0,21 de una maligna real de val a su vecina de train)
- Conclusión: no hay indicios de copia (mediana sintética → train 3,14–3,26 frente a 3,19 de val → train). Aun así, si las imágenes de origen fueran de pacientes, las sintéticas derivan de sus datos y las trataríamos como dato personal mientras no se demuestre lo contrario.

## 9. Monitorización post-despliegue
- Qué se mide: la tasa de rellamadas por falsos positivos y los cánceres detectados por cada 1000 mujeres cribadas (el resultado del radiólogo con la IA), el ruido y el contraste de las imágenes que llegan (σ estimado y gamma), y la sensibilidad con los cánceres de intervalo (los que aparecen entre dos rondas de cribado).
- Frecuencia: semanal la deriva de las imágenes y las rellamadas, como en el ejemplo de referencia. La tasa de detección y la sensibilidad, una vez al año: a 6–7 por 1000 hacen falta unas 6500 mujeres cribadas para reunir tantos cánceres como nuestro test (42), y la sensibilidad exige esperar a los cánceres de intervalo.
- Qué dispara una revisión: imágenes por encima del límite de uso de la sección 5; falsas rellamadas por encima del 3 % (criterio de calidad del cribado de mama); menos de 2,5 cánceres detectados por 1000; sensibilidad por debajo de 0,75. Los dos últimos son los mínimos aceptables para radiólogos en cribado de Lehman et al. (Radiology, 2017), donde el radiólogo medio tiene sensibilidad 0,87 y detecta 5,1 por 1000.

## 10. Declaración
«Los abajo firmantes declaran que las limitaciones recogidas en el apartado 6 son las detectadas experimentalmente y que no se ha omitido ninguna limitación conocida.»
Firmas: ______________ ______________ ______________
