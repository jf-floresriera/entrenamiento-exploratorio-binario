# Etapa 1 — Reentrenamiento del clasificador de calidad de imagen (Good/Bad)

**Autor:** Jesús Enrique Flores-Riera
**Fecha:** 11 de diciembre de 2026
**Manuscrito:** *From Field to Pixel* — respuesta a la revisión
**Presentación interactiva:** [`results/presentacion/index.html`](presentacion/index.html) (abrir en el navegador; se navega con flechas, rueda del ratón o botones)

---

## 1. Resumen

Se reentrenaron los seis clasificadores de la Etapa 1 con un único protocolo, tres semillas y una partición sin fuga temporal. Las 18 corridas terminaron sin fallas.

- **Exactitud en test:** las seis arquitecturas quedan entre **94,2 % y 95,6 %** (media de 3 semillas).
- **Mejor modelo:** Xception, con 95,6 ± 0,1 %. Las otras CNN quedan a menos de 0,5 puntos.
- **Cambios frente al manuscrito:**
  - InceptionV3 deja de «colapsar»: el colapso era un error de evaluación.
  - El 97,4 % de Xception no se reproduce.
- **Limitación principal:** el subconjunto robot 2025 (66 % del test) alcanza ~99 % porque allí la clase coincide con la fecha de captura. La medida más representativa es el **robot 2024: 87–89 %**.

## 2. Por qué hubo que reentrenar

La revisión de la Tabla 1 del manuscrito (ver [`docs/diagnostico_etapa1.md`](../docs/diagnostico_etapa1.md)) encontró cuatro problemas.

1. **Varias corridas mezcladas.** La tabla combinaba valores de al menos tres corridas y declaraba «media de 3 semillas», pero era una sola corrida.
2. **InceptionV3.**
   - La Tabla 1 decía 0,892 y la Figura 2 mostraba 0,502 (todo predicho como Bad).
   - La causa: al reconstruir el modelo con `weights=None`, torchvision desactiva `transform_input`. La red recibía en test una entrada normalizada de otra forma que en el entrenamiento.
3. **Xception.** Tenía 0,974 en test frente a una validación máxima de 0,913. Ningún otro modelo mostraba ese salto.
4. **Fuga temporal.** El 67,6 % de las imágenes de test del robot tenían una imagen de entrenamiento tomada a ≤ 2 s.

## 3. Métodos

### 3.1 Datos y partición

| Partición | Imágenes | Bad | Good | % |
|---|---:|---:|---:|---:|
| Train | 6.132 | 3.066 | 3.066 | 73,1 |
| Validación | 1.142 | 571 | 571 | 13,6 |
| Test | 1.118 | 559 | 559 | 13,3 |
| **Total** | **8.392** | | | |

**Cómo se hizo la partición:**
- Se agrupó por **bloques temporales de 10 min** (226 grupos del robot; semilla de partición 146). Cada bloque completo cae en una sola partición.
- Se excluyeron 424 imágenes para balancear las clases.
- El test incluye 743 imágenes del robot 2025, 325 del robot 2024 y 50 de celular.

**Auditorías** (en `results/audit/`):
- Fuga a ≤ 2 s: bajó de 69,6 % / 67,6 % (val/test) a **0,1 % / 0,1 %**.
- Duplicados exactos entre particiones: **0**.
- Pares casi idénticos (pHash, distancia de Hamming ≤ 4): **142**. Muchos unen fechas distintas, lo que sugiere cuadros degradados más que la misma escena. Su efecto máximo posible sobre la exactitud de test es de ~0,6 puntos. No se eliminó ninguno.
- Resolución por clase: dentro de cada fuente, las dos clases tienen la misma resolución, así que el modelo no puede usarla como atajo.

### 3.2 Modelos y entrenamiento

**Modelos**, todos preentrenados en ImageNet (Deng et al., 2009):
- ResNet50 (He et al., 2016)
- DenseNet201 (Huang et al., 2017)
- InceptionV3 (Szegedy et al., 2016)
- Xception (Chollet, 2017)
- YOLOv8n-cls (Jocher et al., 2023)
- YOLO11n-cls (Jocher & Qiu, 2024)

**Implementación:** PyTorch (Paszke et al., 2019), timm (Wightman, 2019) y Ultralytics.

**Protocolo** (igual para los seis modelos):
- Optimizador AdamW (Loshchilov & Hutter, 2019), lr 1e-4, batch 32.
- Máximo 25 épocas, con early stopping (paciencia 3).
- Checkpoint por máxima exactitud de validación.
- Resolución nativa de cada arquitectura: 224 px para ResNet, DenseNet y YOLO; 299 px para Inception y Xception.
- Semillas 42, 123 y 2026.

**Particularidades:**
- Las CNN usan además `weight_decay = 1e-4` y `ReduceLROnPlateau` (factor 0,5, paciencia 1). Esto debe declararse en §2.5.
- Los YOLO usan lr fijo y solo aumentos geométricos.

**Evaluación:**
- Métricas: exactitud, precisión, recall, F1 macro, κ de Cohen, MCC y ROC-AUC (scikit-learn; Pedregosa et al., 2011).
- Intervalos de confianza al 95 % por bootstrap con 1.000 réplicas (Efron & Tibshirani, 1993), tanto globales como por fuente.
- Energía y CO₂ medidos con CodeCarbon (s. f.).

### 3.3 Ejecución

**Equipo y tiempos:** una GPU de 12 GB. El 11-dic-2026 las 18 corridas se ejecutaron de 08:20 a 18:34.

**Supervisor** (`scripts/supervisor.py`):
- Lanza un proceso por corrida y la reintenta si falla.
- Reanuda por época, sumando la energía de cada tramo.
- Usa un candado para que no corran dos instancias a la vez.
- Sube los resultados a GitHub después de cada corrida.

**Incidencias:**
- Una sola corrida se reanudó: Xception con semilla 42, tras un reinicio controlado. Se perdió 0 épocas.
- No hubo fallas ni reintentos.
- Detalles en [`BITACORA.md`](BITACORA.md).

## 4. Resultados

### 4.1 Tabla 1 — test (media ± DE, 3 semillas, n = 1.118)

| Modelo | Exactitud | F1 macro | κ | MCC | ROC-AUC | CV % |
|---|---|---|---:|---:|---:|---:|
| ResNet50 | 0,953 ± 0,005 | 0,953 ± 0,004 | 0,906 | 0,907 | 0,991 | 0,47 |
| DenseNet201 | 0,951 ± 0,005 | 0,951 ± 0,005 | 0,903 | 0,903 | 0,992 | 0,57 |
| InceptionV3 | 0,952 ± 0,003 | 0,952 ± 0,003 | 0,905 | 0,905 | 0,992 | 0,30 |
| **Xception** | **0,956 ± 0,001** | **0,956 ± 0,001** | **0,911** | **0,912** | 0,992 | 0,05 |
| YOLOv8n-cls | 0,943 ± 0,007 | 0,943 ± 0,007 | 0,887 | 0,887 | 0,989 | 0,76 |
| YOLO11n-cls | 0,942 ± 0,004 | 0,942 ± 0,004 | 0,884 | 0,884 | 0,984 | 0,38 |

- La Tabla 1 lista para el manuscrito está en [`Table1_for_manuscript.csv`](Table1_for_manuscript.csv).
- Los valores de cada corrida están en [`TableS2_per_run.csv`](TableS2_per_run.csv).

### 4.2 Comparación con el manuscrito

| Modelo | Manuscrito (1 corrida, n = 1.194) | Ahora (3 semillas) | Δ (puntos) |
|---|---:|---:|---:|
| ResNet50 | 0,925 | 0,953 | +2,8 |
| DenseNet201 | 0,910 | 0,951 | +4,1 |
| InceptionV3 | 0,892 (tabla) / 0,502 (figura) | 0,952 | +6,0 / +45,0 |
| Xception | 0,974 | 0,956 | −1,8 |
| YOLOv8n-cls | 0,919 | 0,943 | +2,4 |
| YOLO11n-cls | 0,930 | 0,942 | +1,2 |

> **Atención:** los dos tests no son iguales. El del manuscrito tenía 1.194 imágenes de robot con fuga temporal. El actual tiene 1.118 imágenes, partición por grupos e incluye celular. Las diferencias no deben leerse como «mejora del modelo», sino como el resultado de un protocolo corregido.

**Conclusiones que cambian:**
- Ya no hay una arquitectura claramente superior: las cuatro CNN quedan dentro de 0,5 puntos.
- YOLOv8n y YOLO11n están empatados. La frase «YOLOv11n produjo menos errores que YOLOv8n» debe retirarse.

### 4.3 Matrices de confusión (suma de 3 semillas, n = 3.354)

| Modelo | Bad→Bad | Bad→Good | Good→Bad | Good→Good | Recall Bad | Recall Good |
|---|---:|---:|---:|---:|---:|---:|
| ResNet50 | 1.568 | 109 | 48 | 1.629 | 93,5 % | 97,1 % |
| DenseNet201 | 1.571 | 106 | 57 | 1.620 | 93,7 % | 96,6 % |
| InceptionV3 | 1.567 | 110 | 50 | 1.627 | 93,4 % | 97,0 % |
| Xception | 1.570 | 107 | 42 | 1.635 | 93,6 % | 97,5 % |
| YOLOv8n-cls | 1.571 | 106 | 84 | 1.593 | 93,7 % | 95,0 % |
| YOLO11n-cls | 1.572 | 105 | 89 | 1.588 | 93,7 % | 94,7 % |

- **Error dominante:** Bad→Good, ~35 imágenes por modelo y semilla (≈ 6,3 % de las Bad). Son imágenes malas que pasarían a la Etapa 2, y conviene mencionarlo al justificar la curación.
- **YOLO frente a CNN:** los YOLO descartan más imágenes buenas (Good→Bad) que las CNN.

### 4.4 Desglose por fuente (media ± DE; IC 95 % bootstrap promedio de las semillas)

| Modelo | Robot 2024 (n = 325) | Robot 2025 (n = 743) | Celular (n = 50) |
|---|---|---|---|
| ResNet50 | 0,876 ± 0,012 [0,839–0,910] | 0,994 ± 0,002 | 0,847 ± 0,058 [0,74–0,93] |
| DenseNet201 | 0,872 ± 0,002 [0,836–0,906] | 0,992 ± 0,003 | 0,867 ± 0,081 [0,77–0,95] |
| InceptionV3 | 0,877 ± 0,003 [0,840–0,911] | 0,992 ± 0,002 | 0,853 ± 0,046 [0,75–0,94] |
| Xception | 0,887 ± 0,002 [0,852–0,919] | 0,994 ± 0,003 | 0,827 ± 0,023 [0,72–0,93] |
| YOLOv8n-cls | 0,870 ± 0,013 [0,831–0,906] | 0,983 ± 0,003 | 0,827 ± 0,046 [0,71–0,92] |
| YOLO11n-cls | 0,880 ± 0,011 [0,844–0,915] | 0,979 ± 0,002 | 0,800 ± 0,040 [0,67–0,91] |

**Lectura:**
- **Robot 2025:** es casi trivial. Las imágenes del 10 y 11 de julio son todas Bad y las del 22 de julio son todas Good. El modelo puede estar reconociendo la sesión de captura más que la calidad, así que hay que **declararlo como limitación**.
- **Robot 2024:** tiene ambas clases en cada día. Es la medida más representativa (87–89 %) y coincide con la validación (~90 %).
- **Celular:** solo hay 50 imágenes, así que los intervalos son amplios (±10 puntos) y no permiten ordenar los modelos.

### 4.5 Validación frente a test

| Modelo | Validación | Test | Diferencia |
|---|---:|---:|---:|
| ResNet50 | 0,903 | 0,953 | +5,0 |
| DenseNet201 | 0,900 | 0,951 | +5,2 |
| InceptionV3 | 0,903 | 0,952 | +4,9 |
| Xception | 0,908 | 0,956 | +4,8 |
| YOLOv8n-cls | 0,887 | 0,943 | +5,7 |
| YOLO11n-cls | 0,893 | 0,942 | +4,9 |
| *Xception (manuscrito)* | *0,913* | *0,974* | *+6,1* |

- La diferencia de ~5 puntos es **igual para todos los modelos**. Se explica por la mayor proporción de robot 2025 en el test.
- En el manuscrito solo Xception saltaba, y eso apuntaba a un problema de esa corrida.

### 4.6 Imágenes de celular (suma de 3 semillas; 75 Bad + 75 Good por modelo)

| Modelo | Bad→Bad | Bad→Good | Good→Bad | Good→Good | Exactitud | Recall Bad celular | Recall Bad robot |
|---|---:|---:|---:|---:|---:|---:|---:|
| ResNet50 | 55 | 20 | 3 | 72 | 0,847 | 73 % | 94 % |
| DenseNet201 | 57 | 18 | 2 | 73 | 0,867 | 76 % | 95 % |
| InceptionV3 | 55 | 20 | 2 | 73 | 0,853 | 73 % | 94 % |
| Xception | 53 | 22 | 4 | 71 | 0,827 | 71 % | 95 % |
| YOLOv8n-cls | 51 | 24 | 2 | 73 | 0,827 | 68 % | 95 % |
| YOLO11n-cls | 48 | 27 | 3 | 72 | 0,800 | 64 % | 95 % |

**Lectura:**
- En celular, **1 de cada 4 imágenes Bad pasa como Good** (recall Bad 64–76 % frente a ~95 % en el robot).
- Las imágenes Good de celular casi nunca se descartan (recall Good 95–97 %).

**¿Mejoran las imágenes de celular el dataset?** Con los datos actuales no se puede afirmar. Todos los modelos se entrenaron con robot + celular. Para responderlo hace falta un experimento de ablación: entrenar solo con robot y evaluar en el mismo test.

### 4.7 Pruebas estadísticas pareadas

Los 6 modelos se evaluaron sobre las mismas 1.118 imágenes, así que las pruebas son pareadas. Se calcularon con `scripts/estadistica_stage1.py` (SciPy; Virtanen et al., 2020).
- McNemar (McNemar, 1947): se aplica por semilla.
- Friedman (Friedman, 1937) con post-hoc de Nemenyi (Nemenyi, 1963; Demšar, 2006), Wilcoxon (Wilcoxon, 1945) y bootstrap pareado (Efron & Tibshirani, 1993; 5.000 réplicas): usan la exactitud por imagen promediada en las 3 semillas.
- Comparaciones múltiples: corrección de Holm (1979).

| Prueba | Resultado | Pares significativos (α = 0,05) |
|---|---|---|
| Friedman | χ²(5) = 8,02; p = 0,155 | No hay diferencias globales |
| Nemenyi | CD = 0,226; rangos medios 3,470–3,536 | 0 de 15 |
| McNemar (por semilla) | 8 de 45 con p < 0,05 sin corregir | 0 de 45 tras Holm |
| Wilcoxon | — | 1 de 15 tras Holm: Xception > YOLO11n-cls (p = 0,023) |
| Bootstrap pareado | 5 de 15 IC 95 % sin el 0 (sin corregir) | 0 de 15 tras Holm |

**McNemar entre cada par de modelos (¿cuál es el mejor?)**

Se usaron dos variantes:
- **Voto de 3 semillas:** la predicción de cada modelo es la mayoría por imagen; n = 1.118.
- **3 semillas agrupadas:** n = 3.354 pares.

| Modelo | Exactitud (voto) | Pares que gana tras Holm (voto) | Pares que gana tras Holm (agrupado) |
|---|---:|---:|---:|
| ResNet50 | 0,962 | 0 (2 sin corregir: frente a YOLOv8n y YOLO11n) | 0 |
| DenseNet201 | 0,959 | 0 | 0 |
| Xception | 0,959 | 0 | **1: frente a YOLO11n-cls (118 vs 73; p Holm = 0,021)** |
| InceptionV3 | 0,955 | 0 | 0 |
| YOLO11n-cls | 0,946 | 0 | 0 |
| YOLOv8n-cls | 0,945 | 0 | 0 |

**Conclusión de McNemar:**
- Con el voto de las 3 semillas, ResNet50 es el que más acierta (96,2 %), pero ningún par difiere tras la corrección de Holm. El caso más cercano es ResNet50 frente a YOLO11n-cls (29 vs 11; p Holm = 0,096).
- Con las semillas agrupadas, solo Xception supera significativamente a YOLO11n-cls.
- **No hay un «mejor modelo» estadísticamente.** Las cuatro CNN son equivalentes, y la ventaja sobre los YOLO es pequeña (~1 punto).
- Tablas: `results/estadistica/mcnemar_modelos_voto_global.csv` y `mcnemar_modelos_agrupado_global.csv`.

**Diferencias de exactitud por bootstrap** (puntos; IC 95 %):
- CNN − YOLO: entre +0,8 y +1,3 puntos. Por ejemplo, Xception − YOLO11n-cls: +1,34 [0,39; 2,33], p de Holm = 0,096.
- Entre CNN: entre −0,4 y +0,2 puntos.

**Conclusión:**
- Las cuatro CNN son estadísticamente equivalentes.
- La ventaja de ~1 punto de las CNN sobre los YOLO es consistente, pero solo una prueba (Wilcoxon, Xception frente a YOLO11n-cls) la confirma tras corregir por comparaciones múltiples.
- Los resultados completos están en `results/estadistica/`.

### 4.8 Costo computacional (media por corrida)

| Modelo | Épocas | Mejor época | Minutos | kWh | g CO₂/época | ms/imagen |
|---|---:|---:|---:|---:|---:|---:|
| ResNet50 | 8,3 | 5,3 | 30,0 | 0,068 | 1,48 | 36,5 |
| DenseNet201 | 6,0 | 3,0 | 20,6 | 0,052 | 1,61 | 65,7 |
| InceptionV3 | 7,0 | 4,0 | 25,7 | 0,060 | 1,63 | 43,7 |
| Xception | 7,0 | 4,0 | 32,7 | 0,086 | 2,29 | 35,7 |
| YOLOv8n-cls | 11,3 | 8,3 | 41,8 | 0,078 | 1,28 | 33,0 |
| YOLO11n-cls | 7,7 | 4,7 | 35,0 | 0,065 | 1,56 | 41,4 |

- Energía total de las 18 corridas: **1,23 kWh**.
- El early stopping cortó entre la época 4 y la 12 de un máximo de 25.

## 5. Cambios recomendados en el manuscrito

1. **Tabla 1 y Tabla S2:** reemplazar por `Table1_for_manuscript.csv` y `TableS2_per_run.csv`.
2. **Figura 2:** usar `results/figuras/01_panel_stage1_accuracy_loss_confusion_seed42.*`. Los paneles YOLO muestran Top-1 frente a Top-5, como en el artículo.
3. **Nueva tabla o párrafo:** desglose por fuente con IC 95 % (sección 4.4).
4. **Métodos §2.5:** describir:
   - la partición por grupos temporales de 10 min;
   - el checkpoint por máxima exactitud de validación;
   - la resolución nativa;
   - `weight_decay` y `ReduceLROnPlateau` en las CNN;
   - las tres semillas.
5. **Discusión:**
   - Retirar la interpretación del colapso de InceptionV3.
   - Retirar la superioridad de Xception (97,4 %).
   - Retirar la comparación YOLO11n > YOLOv8n.
6. **Limitaciones:** declarar la confusión clase–fecha del robot 2025 y el tamaño reducido del subconjunto de celular.

## 6. Reproducibilidad

- **Código:** `stage1_iqa_benchmark.py`, `scripts/supervisor.py`, `scripts/figura2_stage1.py` y `scripts/generar_presentacion.py`.
- **Entorno:** `requirements-lock.txt` (torch 2.11.0 + cu128, timm 1.0.32, ultralytics 8.4.233, codecarbon 3.3.3, scikit-learn 1.7.2).
- **Guía paso a paso:** [`REPRODUCIR.md`](../REPRODUCIR.md). El dataset se verifica contra el manifiesto con SHA-256 (`scripts/verificar_copia.py`).
- **Lo que no está en el repositorio:** imágenes, manifiestos, pesos (`.pt`) y CSV por imagen, por acuerdos de confidencialidad.
- **Presentación:** se regenera con `python scripts/generar_presentacion.py`. Solo lee los resultados agregados de `results/`.

## Referencias

Chollet, F. (2017). Xception: Deep learning with depthwise separable convolutions. En *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 1251–1258). https://doi.org/10.1109/CVPR.2017.195

CodeCarbon. (s. f.). *CodeCarbon* (Versión 3.3.3) [Software]. https://github.com/mlco2/codecarbon

Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research, 7*, 1–30.

Deng, J., Dong, W., Socher, R., Li, L.-J., Li, K., & Fei-Fei, L. (2009). ImageNet: A large-scale hierarchical image database. En *2009 IEEE Conference on Computer Vision and Pattern Recognition* (pp. 248–255). https://doi.org/10.1109/CVPR.2009.5206848

Efron, B., & Tibshirani, R. J. (1993). *An introduction to the bootstrap*. Chapman & Hall.

Friedman, M. (1937). The use of ranks to avoid the assumption of normality implicit in the analysis of variance. *Journal of the American Statistical Association, 32*(200), 675–701. https://doi.org/10.1080/01621459.1937.10503522

He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. En *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 770–778). https://doi.org/10.1109/CVPR.2016.90

Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. En *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 4700–4708). https://doi.org/10.1109/CVPR.2017.243

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70.

Jocher, G., Chaurasia, A., & Qiu, J. (2023). *Ultralytics YOLOv8* (Versión 8.0.0) [Software]. https://github.com/ultralytics/ultralytics

Jocher, G., & Qiu, J. (2024). *Ultralytics YOLO11* (Versión 11.0.0) [Software]. https://github.com/ultralytics/ultralytics

Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. En *International Conference on Learning Representations*.

McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. *Psychometrika, 12*(2), 153–157. https://doi.org/10.1007/BF02295996

Nemenyi, P. B. (1963). *Distribution-free multiple comparisons* [Tesis doctoral, Princeton University].

Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., … Chintala, S. (2019). PyTorch: An imperative style, high-performance deep learning library. En *Advances in Neural Information Processing Systems, 32* (pp. 8024–8035).

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., … Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*, 2825–2830.

Szegedy, C., Vanhoucke, V., Ioffe, S., Shlens, J., & Wojna, Z. (2016). Rethinking the Inception architecture for computer vision. En *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition* (pp. 2818–2826). https://doi.org/10.1109/CVPR.2016.308

Virtanen, P., Gommers, R., Oliphant, T. E., Haberland, M., Reddy, T., Cournapeau, D., … SciPy 1.0 Contributors. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods, 17*, 261–272. https://doi.org/10.1038/s41592-019-0686-2

Wightman, R. (2019). *PyTorch image models* [Software]. GitHub. https://github.com/huggingface/pytorch-image-models

Wilcoxon, F. (1945). Individual comparisons by ranking methods. *Biometrics Bulletin, 1*(6), 80–83. https://doi.org/10.2307/3001968
