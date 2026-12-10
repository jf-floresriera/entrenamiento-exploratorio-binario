# Ampliación del dataset IQA con imágenes de celular: reporte de curación y métodos


## Resumen

El dataset de la etapa 1 (IQA Good/Bad) pasó de 7.912 imágenes del robot Solinftec a **8.816 imágenes de dos fuentes** (robot + celular), balanceadas y divididas exactamente 70/15/15. Responde a la solicitud del revisor de agregar imágenes para hacer el modelo más robusto a otras condiciones de adquisición.

Pasos, en orden:

1. Curación de las 1.012 imágenes de celular: se quitaron redundancias, se excluyeron imágenes no pertinentes y se corrigieron etiquetas con los criterios de la sección 2.2.3. Quedaron 757.
2. División del celular 70/15/15, agrupada por similitud visual para que una escena no quede en dos particiones. Val y test solo con imágenes reales.
3. Simulación de 297 imágenes Bad, solo en train del celular, para balancear las clases.
4. Unión con Solinftec con prefijos `solinftec_` y `phone_`, eliminación de 34 duplicados exactos del robot y reajuste a 70/15/15 balanceado.

| Partición | Solinftec | Celular | Total | % |
| --- | --- | --- | --- | --- |
| train | 5.334 | 838 (297 sintéticas) | 6.172 | 70,0 |
| val | 1.272 | 50 | 1.322 | 15,0 |
| test | 1.272 | 50 | 1.322 | 15,0 |
| **Total** | **7.878** | **938** | **8.816** | 100 |

En todas las particiones Good = Bad. Ruta para entrenar: `F:/experiments_binary/cls_data_combined`.

## Datos de partida

Las dos fuentes llegaron con balances muy distintos: Solinftec ~50/50 y celular 83/17.

| Fuente | Carpeta | Good | Bad | Características |
| --- | --- | --- | --- | --- |
| Solinftec (robot) | `F:/experiments_binary/cls_data_balanced` | 3.971 | 3.971 | Ya dividido en train/val/test (2.779/595/597 por clase). Cámaras CamOne a CamFour de 4208×3120 px y una cámara de 640×480 px. Defectos Bad: desenfoque por movimiento, desenfoque de foco (hoja cerca de la lente) y sobreexposición. |
| Celular | `Imagenes Prof. Joaquín/good`, `/bad` | 845 | 167 | Recibidas por WhatsApp (recomprimidas y sin EXIF). Resoluciones mezcladas: sobre todo 3024×4032 px; también 960×1280 y 1600×1066. Defectos Bad: sobre todo de encuadre (edificios, cielo, macetas, mano u hoja tapando) y algo de desenfoque. |

- La carpeta del robot tiene 7.942 imágenes y el artículo reporta 7.912. Contiene los 15 duplicados que el artículo dice haber eliminado, así que es la versión anterior a esa limpieza (ver sección de unión).
- Los nombres de WhatsApp (`WhatsApp Image AAAA-MM-DD at H.MM.SS`, `IMG-AAAAMMDD-WAnnnn`) registran cuándo se recibió o guardó la imagen, no cuándo se tomó. Cientos comparten el mismo segundo. **No sirven para el filtro temporal de 5 min del artículo.**

## Curación del dataset de celular

De 1.012 imágenes quedaron **757 (585 Good, 172 Bad)**. La mayor pérdida fue por redundancia: ráfagas de 2 a 10 fotos casi idénticas.

| Decisión | Good | Bad | Criterio |
| --- | --- | --- | --- |
| Excluida por redundante | 246 | 8 | Una sola copia por grupo de casi-duplicados (la más nítida). Duplicado exacto: SHA-256. Casi-duplicado: hash perceptual (pHash DCT de 64 bits) con distancia de Hamming ≤ 10. |
| Excluida por no pertinente | 1 | 0 | Imagen con una marca roja dibujada encima. |
| Reetiquetada Good → Bad | 13 | — | 5 por desenfoque (criterio i, frames de video borrosos) y 8 por encuadre (criterio iii: macetas o suelo dominan, o aparece un objeto no agronómico como un zapato). |
| Conservada | 585 | 159 + 13 | — |

**Grupos de etiqueta contradictoria.** Seis grupos de casi-duplicados tenían la misma escena marcada como Good y como Bad. Se resolvieron a mano:

- Se conservó la etiqueta mayoritaria: dos grupos quedaron en Good.
- Se aplicó el criterio de encuadre o desenfoque: tres grupos quedaron en Bad.
- En un grupo se conservaron una Good y una Bad, porque la Bad tiene una obstrucción visible. Ambas comparten grupo para la división.

**Candidatas por métricas objetivas.** Para cada imagen se calcularon, a 1.024 px de lado largo:

- Nitidez: varianza del Laplaciano sobre la vegetación (máscara ExG > 0,05) y Tenengrad.
- Exposición: brillo medio y porcentaje de píxeles ≥ 250 y ≤ 10.
- Encuadre: fracción de vegetación (ExG) y fracción de cielo o blanco.

Los umbrales se calibraron con las Bad reales. Fue candidata a Bad toda Good con nitidez < percentil 10 de las Bad (44,2) o con fracción de vegetación < percentil 25 de las Bad (0,516). Hubo 29 candidatas y la decisión final fue por inspección visual: 13 pasaron a Bad. Las demás eran hojas en primer plano nítidas, es decir, falsos positivos de la métrica.

En el celular, las métricas de nitidez y exposición casi no separan Good de Bad (medianas de varianza del Laplaciano sobre vegetación: 227 en ambas), porque allí las Bad son sobre todo de encuadre. Por eso la revisión visual fue necesaria.

## División del celular (70/15/15)

Las Bad reales del celular quedaron divididas 122/25/25 (71/14,5/14,5). Val y test tienen solo imágenes reales y están balanceados.

- **Agrupamiento antes de dividir.** Se unieron en un mismo grupo las imágenes con pHash a distancia de Hamming ≤ 16 y los grupos de casi-duplicados de la curación. Resultaron 594 grupos de 1 a 7 imágenes. Con un umbral de 18 todo colapsaba en un grupo de 233, y agrupar por hora de archivo no sirve (ver Datos de partida).
- **División.** `StratifiedGroupKFold` con 7 folds y semilla 42: fold 0 para test, fold 1 para val y el resto para train. Ningún grupo queda en dos particiones (verificado en el script).
- **Balance de val y test.** Se eligieron Good al azar hasta igualar las Bad reales de cada partición. Se descartaron 116 Good reales que, por su grupo, no podían ir a train sin causar fuga.

| Celular | Good | Bad reales | Bad sintéticas | Total |
| --- | --- | --- | --- | --- |
| train | 419 | 122 | 297 | 838 |
| val | 25 | 25 | 0 | 50 |
| test | 25 | 25 | 0 | 50 |

Por sí solo, el celular no queda en 70/15/15 sobre el total (89/5/5), porque el límite son las 172 Bad reales. La proporción 70/15/15 se cumple en el dataset combinado.

## Simulación de imágenes Bad (solo train del celular)

Se generaron **297 imágenes Bad sintéticas**, cada una a partir de una Good distinta de train del celular, para igualar 419 Good con 419 Bad. No hay sintéticas en val ni en test.

No se simuló el encuadre (criterio iii): un recorte artificial puede seguir pareciendo una imagen Good. Los defectos de encuadre del celular quedan representados por las Bad reales.

| Degradación | Criterio 2.2.3 | Parámetros (relativos al lado largo L) | n |
| --- | --- | --- | --- |
| Desenfoque por movimiento | (i) | Kernel lineal de longitud 2,5–6 % de L, ángulo 0–180° | 86 |
| Desenfoque de foco | (i) | Kernel de disco de radio 1,2–3 % de L | 71 |
| Reflejo / destello local | (ii) localizada | Halo radial de 35–60 % de L, intensidad 0,85–1,0 y ganancia 1,15 | 59 |
| Sobreexposición global | (ii) global | Ganancia 1,7–2,6 y gamma 0,55–0,8, con recorte | 46 |
| Subexposición global | (ii) global | Ganancia 0,2–0,4, gamma 1,4–2,0 y ruido gaussiano σ = 3–8 | 35 |

- Las intensidades se calibraron con los defectos Bad del robot y son relativas a la resolución, para que el defecto se vea moderado o severo también a 224×224 px.
- Los desenfoques se aplican a 1/4 de la resolución y se reescalan. Las imágenes se guardan en su resolución original como JPEG de calidad 80–92, elegida al azar, para no dejar una huella de tamaño o compresión que la red pueda aprender.
- Probabilidades de muestreo: movimiento 0,30, foco 0,25, reflejo 0,20, sobreexposición 0,15 y subexposición 0,10. Semilla 42.
- Cada sintética queda registrada con su imagen de origen, el tipo de degradación y sus parámetros (`manifiesto.csv`). Los nombres terminan en `_simNNN_<tipo>.jpg`.
- Revisión visual: las degradaciones son claramente Bad. El reflejo se ve más marcado y artificial que los demás; se mantuvo, pero conviene mencionarlo como limitación o suavizarlo si lo pide un revisor.

Hay una hoja de ejemplos original/degradada por tipo en `dataset_celular_split/muestras_sinteticas.jpg`, útil como figura suplementaria.

## Unión con Solinftec y ajuste a 70/15/15

El dataset combinado tiene 8.816 imágenes, sin duplicados exactos, con Good = Bad en cada partición y una división de 70,0/15,0/15,0.

1. **Copia y renombrado.** Las dos fuentes se copiaron (los originales no se tocaron) a `cls_data_combined/{train,val,test}/{Good,Bad}` con el prefijo `solinftec_` o `phone_`. Las carpetas de clase se llaman como en el robot, así que el índice de clase no cambia.
2. **Duplicados exactos (SHA-256).** Se encontraron 34 pares, todos del robot: 15 cruzaban particiones (9 test–train, 6 train–val) y 19 estaban dentro de una misma partición (17 en train, 1 en val, 1 en test). En cada par se dejó una sola copia. Cuando el par cruzaba particiones se conservó la de val o test, como hizo el artículo, que solo redujo train.
3. **Ajuste a 70/15/15.** Se pasaron 162 imágenes del robot de train a val (83) y test (79), al azar con semilla 42, hasta tener 636 por clase en cada una. Se intentó elegir imágenes sin otra captura a menos de 5 min, pero solo 3 cumplían: el robot dispara varias cámaras casi a la vez.
4. **Balance de train.** Se quitaron al azar 30 Bad del robot en train, para que hubiera 3.086 imágenes por clase.

| Partición | Solinftec Good | Solinftec Bad | Phone Good | Phone Bad | Total |
| --- | --- | --- | --- | --- | --- |
| train | 2.667 | 2.667 | 419 | 419 | 6.172 |
| val | 636 | 636 | 25 | 25 | 1.322 |
| test | 636 | 636 | 25 | 25 | 1.322 |

Nada se borró: lo retirado (34 duplicados y 30 por balance) está en `cls_data_combined/_excluidas/`. El script comprobó que los conteos en disco coinciden con el manifiesto y que no quedan duplicados exactos.

## Puntos a cuidar al escribir el artículo

Los resultados de la etapa 1 deben recalcularse: cambiaron val y test del robot, así que las métricas actuales del artículo ya no son comparables.

**Cifras que cambian en el texto**

| Dónde | Antes | Ahora |
| --- | --- | --- |
| Fuentes de imagen (2.3.1) | Solo plataforma Solinftec | Solinftec + celular |
| Total final | 7.912 | 8.816 |
| Train / val / test | 5.528 / 1.190 / 1.194 | 6.172 / 1.322 / 1.322 |
| Duplicados exactos eliminados | 15 | 34 (15 entre particiones + 19 dentro de una partición) |
| Balance de train | Ligera diferencia entre clases | Exactamente balanceado |
| Estimación de tiempo de curación manual (Tablas S3/S4) | Proyectada a 7.912 imágenes | Reproyectar a 8.816 |

**Qué reportar**

- [ ] Reentrenar y reevaluar los 6 modelos con `cls_data_combined`.
- [ ] Métricas del test global y por fuente: solo Solinftec (1.272) y solo celular (50). La columna `fuente` del manifiesto permite separarlas.
- [ ] Opcional, pero es lo que mejor demuestra robustez ante el revisor: entrenar solo con Solinftec, evaluar en el test del celular y comparar con el modelo combinado.
- [ ] Figura suplementaria con ejemplos de degradación sintética y tabla con tipos y parámetros.
- [ ] Verificar por qué el artículo reportó 5.528 en train y no 5.526 (diferencia de 2 imágenes con la limpieza actual).

**Limitaciones a declarar**

- El test del celular es pequeño (50 imágenes; 25 Bad reales). Sus métricas tendrán intervalos de confianza amplios: conviene reportarlos (por ejemplo con bootstrap).
- El 71 % de las Bad del celular en train son sintéticas (297 de 419) y no simulan el encuadre. El reflejo sintético es más marcado que uno real.
- Las imágenes de celular pasaron por WhatsApp: recompresión JPEG y sin metadatos de captura. Por eso no se pudo aplicar el filtro temporal de 5 min; se reemplazó por agrupamiento visual con pHash.
- En el robot, las imágenes que pasaron a val y test pueden tener capturas casi simultáneas de otras cámaras en train. La división original tenía la misma condición.
- El contenido del celular es más variado: dosel en campo, hojas en primer plano sostenidas con la mano y plántulas en macetas de invernadero. Las etiquetas siguieron los mismos criterios de la sección 2.2.3.

## Borrador para el manuscrito (sección 2.3.1, en inglés)

Texto propuesto para reemplazar el párrafo del dataset de la etapa 1. Las cifras coinciden con los manifiestos; hay que ajustar la redacción al estilo del artículo.

> The IQA module was developed using images from two acquisition sources: the Solinftec robotic platform, the operational source for autonomous in-field acquisition, and handheld smartphones, added to increase robustness to acquisition device, viewpoint and illumination. All images were labeled with the criteria described in Section 2.2.3.
>
> The smartphone subset (845 Good, 167 Bad) was curated before partitioning. Exact duplicates were identified with SHA-256 hashes and near-duplicates (burst captures) with a 64-bit DCT perceptual hash (Hamming distance ≤ 10); a single, sharpest image was retained per group (254 images removed). One image containing a superimposed annotation was excluded. To audit labels, Good images were screened with objective quality indicators: the variance of the Laplacian within the vegetation mask (excess-green index > 0.05) for sharpness, the fraction of clipped pixels for exposure, and the vegetation fraction for framing, with thresholds calibrated on the Bad class. Flagged images were visually reviewed, and 13 that met at least one Bad criterion were relabeled. Six near-duplicate groups with contradictory labels were resolved by consensus. The curated smartphone subset comprised 585 Good and 172 Bad images.
>
> To prevent leakage between partitions, visually similar smartphone images (perceptual-hash distance ≤ 16) were grouped, and the subset was split 70/15/15 with stratified group k-fold partitioning, so that no group spanned more than one partition. Validation and test partitions contained only real images and were balanced by randomly undersampling the Good class (25 Good and 25 Bad each). To balance the training partition, 297 Bad images were synthesized from distinct Good training images by applying degradations that reproduce the Bad criteria: linear motion blur (kernel length 2.5–6% of the longer image side), defocus blur (disk kernel, radius 1.2–3%), global over-exposure, global under-exposure with sensor noise, and localized over-exposure (glare). Degradation strength was scaled to image resolution so that defects remained visible at the 224 × 224 px model input, and synthetic images were stored at native resolution with randomized JPEG quality (80–92). Framing defects were not synthesized. Synthetic images were used for training only.
>
> For the Solinftec subset (3,971 images per class), exact duplicates were removed with SHA-256 hashes (34 images, 15 of which spanned partitions; in those cases the validation or test copy was retained). The two subsets were merged by partition, and Solinftec training images were randomly reassigned to the validation and test partitions to reach a 70/15/15 split, followed by random undersampling to equalize classes. The final dataset contained 8,816 images (6,172 training, 1,322 validation and 1,322 testing), with equal numbers of Good and Bad images in every partition. The smartphone subset contributed 838 training images (297 synthetic), 50 validation images and 50 test images. Performance was reported on the pooled test set and separately for each acquisition source.

También hay que agregar el origen del celular a la sección 2.2 (equipos, fechas y lugares de captura) y las limitaciones a la Discusión.

## Archivos y scripts

Todo es reproducible con semilla 42. Los scripts están en `F:/experiments_binary/Imagenes Prof. Joaquín/scripts_curacion/` y se corren en orden.

| Script | Qué hace | Salida principal |
| --- | --- | --- |
| `01_analisis_calidad.py` | Métricas de calidad, SHA-256 y pHash del celular (solo lectura) | `reporte_curacion/metricas.csv` |
| `02_propuesta_curacion.py` | Propone redundantes, conflictos y candidatas Good → Bad | `reporte_curacion/propuesta.csv`, `revision_*.jpg` |
| `03_aplicar_curacion.py` | Aplica las decisiones revisadas y copia el celular curado | `dataset_celular_curado/`, `registro_curacion.csv` |
| `04_division_y_simulacion.py` | Agrupamiento pHash, división 70/15/15 y Bad sintéticas | `dataset_celular_split/`, `manifiesto.csv`, `muestras_sinteticas.jpg` |
| `05_unir_robot_y_celular.py` | Copia y renombra las dos fuentes y reporta duplicados | `F:/experiments_binary/cls_data_combined/`, `manifiesto_combinado.csv` |
| `06_dedup_y_70_15_15.py` | Quita duplicados, reajusta a 70/15/15 y balancea train | `cambios_06.csv`, `_excluidas/` |

- **Dataset para entrenar:** `F:/experiments_binary/cls_data_combined` (estructura `train|val|test / Good|Bad`, compatible con ImageFolder, Keras y YOLO-cls).
- **Manifiesto final:** `cls_data_combined/manifiesto_combinado.csv`, con una fila por imagen: partición, clase, fuente, nombre original, si es sintética, tipo de degradación y SHA-256.
- **Originales sin modificar:** `cls_data_balanced/` y `Imagenes Prof. Joaquín/good`, `/bad`.
- **Nota:** si el disco se monta con otra letra en otro equipo, cambia `F:` por la letra nueva en las rutas y en `ROBOT`/`OUT` de los scripts 05 y 06.
