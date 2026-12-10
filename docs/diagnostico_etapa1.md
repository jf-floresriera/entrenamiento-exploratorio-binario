# Revisión del manuscrito "From Field to Pixel…" — diagnóstico y plan

Fecha: 10-dic-2026 · Archivos revisados: el Google Doc *Manuscript_Automated Data Curation for Field Phenotyping* (con sus 101 hilos de comentarios, todos marcados como resueltos) y la carpeta de Drive `experiments_binary` (corrida de nov-2025), más los scripts de figuras y de inferencia.

---

## 1. Conclusión corta

**Tienes razón: en la Etapa 1 se mezclaron números de al menos tres corridas distintas**, y además el script de evaluación tiene dos errores que explican el "colapso" de InceptionV3. No hay forma honesta de arreglarlo solo editando texto: **hay que reentrenar la Etapa 1 (solo la Etapa 1)** con un único script que entrene, evalúe y escriba las tablas. Lo preparé: `stage1_iqa_benchmark.py` (ver §5).

Las Etapas 2 y 3 **no necesitan reentrenamiento ahora**, pero tienen inconsistencias de texto contra tabla que se corrigen a mano (ver §4).

---

## 2. Qué número viene de qué corrida (Etapa 1)

Fuente A = `experiments_binary/metrics/inference_summary_all_models.csv` (nov-2025, `cls_data_balanced`, test n = 1.194: 597 Bad / 597 Good).
Fuente B = matrices codificadas en `stage1_Figure 2_Training_dynamics_and_test_set.py`.

| Modelo | Tabla 1 del manuscrito (P / Acc / R / F1) | Fuente A (Acc) | Fig. 2 (matriz) | Diagnóstico |
|---|---|---|---|---|
| DenseNet201 | 0.914 / 0.910 / 0.910 / 0.910 | 0.910 | [[571,26],[81,516]] → 0.910 | ✔ coincide |
| ResNet50 | 0.925 / 0.925 / 0.925 / 0.925 | 0.925 | [[542,55],[35,562]] → 0.925 | ✔ coincide |
| **InceptionV3** | **0.900 / 0.892 / 0.899 / 0.899** | **0.502** (F1 0.339) | **[[596,1],[594,3]] → 0.502** | ✘ **la tabla viene de OTRA corrida**; el texto y la figura describen el colapso |
| Xception | 0.974 / 0.974 / **0.975** / 0.974 | 0.974 | [[581,16],[15,582]] → 0.974 | ✔ (recall debe ser 0.974) — pero ver ⚠ abajo |
| YOLOv8n-cls | 0.921 / 0.919 / **0.920** / 0.919 | 0.919 | [[569,28],[69,528]] → 0.919 | ✔ (recall debe ser 0.919) |
| YOLO11n-cls | 0.932 / 0.930 / **0.931** / 0.930 | 0.930 | [[538,59],[24,573]] → 0.930 | ✔ (recall debe ser 0.930) |

Con test balanceado (597/597) el recall macro **es igual** a la exactitud; por eso 0.975, 0.920, 0.931 y el 0.892 frente a 0.899 de Inception delatan valores de otra fuente.

### Otras pruebas de mezcla
1. **Tamaño del dataset.** El texto dice 3.971 × 2 = 7.942 − 15 duplicados = 7.927, pero reporta **7.912** (5.528/1.190/1.194). Tu captura de `cls_data_combined` es **otro** dataset: Solinftec 3.939 × 2 + celular 469 × 2 = **8.816** (6.172/1.322/1.322), con 297 imágenes "Bad" sintéticas de celular en train. El manuscrito no menciona ni celulares ni sintéticas en la Etapa 1, aunque Stefania respondió en un comentario que "IQA se reentrenó con robot + referencia".
2. **Tabla 1 dice "media de 3 semillas, CV 0.245–1.606 % (Tabla S2)"**, pero los valores de la Tabla 1 son de una sola corrida (1.163/1.194 = 0.97404 exacto).
3. **YOLO: dos resultados distintos para el mismo test.** `yolo11n…_test_metrics.csv` = 0.908 y `yolov8n…` = 0.930 (best.pt), mientras que la Tabla usa 0.930 y 0.919 (last.pt). El orden entre YOLO11 y YOLOv8 **se invierte** según el checkpoint, así que la frase "YOLOv11n produjo menos errores que YOLOv8n" no se sostiene.
4. ⚠ **Xception: test 0.974 frente a una validación máxima de 0.913** (`xception_history.csv`). Ningún otro modelo muestra ese salto (todos tienen validación ≈ test ≈ 0.92). Es la señal más preocupante: o el checkpoint `xception_best_val_acc.pt` no es de esa misma corrida, o hay casi-duplicados entre train y test. **No conviene publicar 97.4 % sin reproducirlo.**

### Errores del script de evaluación (`22_inference.py`)
- **Evalúa todo a 299 × 299**, pero el manuscrito dice que se entrenó a 224 × 224. Si el entrenamiento fue a 224, cada número de test está medido con un preprocesamiento distinto al del entrenamiento.
- **InceptionV3 se reconstruye con `weights=None`**, y entonces torchvision pone `transform_input=False`. Al entrenar con pesos ImageNet, `transform_input=True`. La red recibe así una entrada normalizada de otra forma: valida bien (0.926) y en test colapsa a una sola clase (0.502). Era exactamente la sospecha del profesor; **no es un "hallazgo científico"**, y el párrafo de la Discusión que lo interpreta así ("instructive rather than incidental…") debe eliminarse.
- **Tiempo de inferencia injusto.** Las CNN se cronometran en lotes de 32 y los YOLO imagen por imagen con `predict()` (que incluye preprocesamiento). Por eso YOLO "parece" 4 veces más lento, y de ahí salen el "446×" y el "1,98 min frente a 8,31 min". Esas cifras deben recalcularse.
- **Checkpoint distinto por modelo.** Las CNN usan el mejor por *val accuracy* y los YOLO usan `last.pt`, pero la sección 2.5 dice "checkpoint con mínima *val loss*".

### Energía y CO₂ (Tabla 1, columna "CO₂/ep (g)")
- Los valores (p. ej. Xception 296,748) son el **CO₂ total del entrenamiento** en g (`models_energy_water_co2.csv`: 0,296748 kg), **no por época**.
- Según `energy_by_model_from_log.csv`, la energía de las CNN parece leída de un **contador acumulado** de un único log de CodeCarbon. El valor "aproximado" del propio modelo es Xception 0,409 kWh, no 0,742. Si es así, las reducciones "98,95 % de CO₂ y 98,52 % de energía" de YOLO frente a Xception están infladas.
- Los YOLO usan otro origen y otra intensidad de carbono (≈ 282 g/kWh, frente a 400 g/kWh en las CNN).

### Métodos que no coinciden con lo que se ejecutó
- "Todos con AdamW, lr 1e-4": en `results.csv` de YOLO el lr sube hasta 1,5e-3 (optimizador automático de Ultralytics con *warm-up*).
- La Fig. 2 muestra "Top-5 accuracy" en un problema de **2 clases**: siempre vale 1,0 y no aporta nada. Hay que quitarla.
- Aumentos de datos: en IQA, los aumentos de brillo, contraste o desenfoque **cambian la etiqueta** (una imagen Good sobreexpuesta artificialmente se vuelve Bad). Hay que declarar que solo se usaron aumentos geométricos; los YOLO, por defecto, usan HSV y RandAugment.
- La partición *group-aware* (por fecha, surco y ventana de 5 min) que redactaste en el comentario del 30-ago **no está en el texto actual**. El texto sigue diciendo solo que las imágenes "dentro de 5 min fueron revisadas".

---

## 3. ¿Hay que reentrenar? → Sí, la Etapa 1, hoy mismo

Motivos: (1) no se puede reconstruir qué corrida produjo cada número; (2) el error de evaluación invalida la comparación; (3) el dataset final cambió (`cls_data_combined`); (4) el profesor exige 3 semillas con media ± DE; (5) el depósito en PURR exige que **cada número sea trazable a un archivo** (comentario de C. Cruz).

**Decisión que tomar antes de lanzar:** el dataset final de la Etapa 1. Recomiendo `cls_data_combined` (robot + celular), porque es coherente con lo que el manuscrito y Stefania afirman. Antes de usarlo, verifica dos cosas:
1. Las 297 "Bad" sintéticas deben estar **solo en train** y generarse **solo a partir de imágenes de train**. Si alguna sale de una imagen Good que está en val o test, hay fuga de datos.
2. Val/test de celular tienen solo 25 + 25 imágenes. Reporta las métricas globales y, aparte, las de robot y celular (el script lo hace con `--phone_pattern`).

Tiempo estimado en la T1000: ~4–5 h por semilla para los 6 modelos → **~13–15 h para las 3 semillas**. Si lo lanzas esta noche, tendrás resultados mañana al mediodía.

---

## 4. Correcciones en Etapas 2, 3 y texto general (sin reentrenar)

**Etapa 2**
- El texto dice que U-Net++ ResNet34 (subconjunto ruidoso) tiene 98,91 % (8.556.298 / 8.650.752), pero la Tabla 1 dice **0,978**. Hay que unificar.
- Solo hay 1 corrida en la Etapa 2: U-Net++ (IoU 0,876) frente a TransUNet (0,873) es una diferencia dentro del ruido. No se puede afirmar que uno "supera" al otro. Y la sección 2.5 dice que las 3 semillas se aplicaron a "todos los clasificadores CNN y YOLO", lo que en realidad cubre solo la Etapa 1. Dilo explícitamente.

**Etapa 3**
- El texto da 482 correctas + 103 errores = **585** (82,39 %), pero el test tiene **588** anotaciones, y la Tabla 1 dice Acc **0,882**. Hay que unificar.
- **Problema de fondo:** en la Tabla 1, los U-Net solos se reportan **por píxel** (PA 0,99, F1 0,39) y los híbridos **por anotación/lesión** (matriz de 585 etiquetas). No son comparables en la misma tabla. Reporta ambos al mismo nivel, o separa las columnas y acláralo en la nota.
- Tiempo de inferencia: 0,433 s/img en la Tabla 1 frente a 9,3 s/img en la validación de extremo a extremo. Explica la diferencia (pipeline completo frente a solo el modelo).

**Validación de extremo a extremo:** las cuentas cuadran (MAE 0,718 → 0,380 = −47,1 %; RMSE −54,9 %; −12 % de CO₂). Pero el CCC con n = 3 medias no tiene valor estadístico. Ya tienes la severidad por imagen (además, PURR la exige): calcula el MAE, el RMSE y el CCC **por imagen** y deja las medias por clase como descriptivas.

**Texto**
- La Discusión repite casi idéntico el párrafo de la asimetría "evaluadores sobreestiman / flujo directo subestima" (dos veces). Elimina uno.
- Elimina la interpretación de InceptionV3 como hallazgo (ver §2).
- 2.2.1: "were data were collected" → "where data were collected". 4: "is required.." (doble punto).
- Título de 2.3.3: "Pest Lesion Segmentation" → "Disease and Pest Lesion Segmentation".

---

## 5. Script de reentrenamiento: `stage1_iqa_benchmark.py`

Qué corrige respecto a lo anterior:
- **Una sola función construye el modelo para entrenar y para evaluar.** InceptionV3 siempre usa `transform_input=True` y `aux_logits=True`, y se entrena con pérdida principal + 0,4 × auxiliar.
- **Resolución nativa por arquitectura** (ResNet/DenseNet 224; Inception/Xception 299; YOLO 224) y la **normalización propia de cada modelo** (Xception de timm usa media/DE 0,5). La misma configuración se usa en train, val y test.
- **Criterio único para los 6 modelos:** *early stopping* (paciencia 3) y checkpoint por **máxima val accuracy**, que es lo único que Ultralytics permite igualar. El texto de 2.5 debe cambiarse en consecuencia.
- **YOLO con AdamW, lr 1e-4, sin *warm-up* y sin aumentos fotométricos**, igual que las CNN.
- **Un CodeCarbon nuevo por corrida**, así la energía no se acumula entre modelos. Se reporta el total en kWh y el CO₂ en g/época de verdad.
- **Tiempo de inferencia justo:** imagen por imagen para todos, con calentamiento de GPU, sin contar la lectura de disco.
- Auditoría de nombres repetidos entre particiones, `metrics.json` por corrida, CSV por imagen, matrices de confusión por semilla y las tablas listas: `Table1_for_manuscript.csv` (media ± DE) y `TableS2_per_run.csv`.
- Se puede interrumpir y reanudar: salta las corridas que ya terminaron.

Lo probé de punta a punta con un dataset sintético (CPU, 1 época): los 6 modelos entrenan, se evalúan y se generan las tablas. **No lo he probado en tu PC con GPU ni con tus imágenes reales**; por eso el primer paso es la prueba `--smoke`.

### Pasos en el PC con Windows
```
pip install torch torchvision timm ultralytics codecarbon scikit-learn pandas
python stage1_iqa_benchmark.py train --data_dir F:/experiments_binary/cls_data_combined --out_dir F:/stage1_runs --smoke
python stage1_iqa_benchmark.py train --data_dir F:/experiments_binary/cls_data_combined --out_dir F:/stage1_runs
python stage1_iqa_benchmark.py aggregate --out_dir F:/stage1_runs
```
(Si tienes una forma de distinguir las fotos de celular por el nombre o la carpeta, añade `--phone_pattern "…"`.)

### Después de que termine
1. Copia `Table1_for_manuscript.csv` a la Tabla 1 (Etapa 1) y `TableS2_per_run.csv` a la Tabla S2.
2. Regenera la Fig. 2 con `history.csv` y las matrices de una semilla (dilo en el pie de figura) y quita "Top-5".
3. Reescribe la sección 2.3.1 con el dataset final (8.816; robot + celular; las 297 sintéticas y cómo se generaron; partición *group-aware*) y la 2.5 (criterio de checkpoint, resolución por modelo, aumentos solo geométricos).
4. Recalcula la Tabla S3 (ahorro de tiempo) con el nuevo tiempo por imagen y los nuevos totales de imágenes.
5. Actualiza el Resumen y las Conclusiones (97,4 %, 99,8 %) con los nuevos valores, sean cuales sean.
