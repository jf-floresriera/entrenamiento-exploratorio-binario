# Instrucciones para el agente (PC Windows con GPU)

Vas a ejecutar, durante la noche y sin supervisión, el reentrenamiento de la **Etapa 1
(IQA binario Good/Bad)** del manuscrito *"From Field to Pixel: A Deep Learning Pipeline for
Automated Image Curation, Leaf Segmentation, and Quantification of Disease and Pest Damage in
Maize"*.

Contexto que debes leer antes de empezar:
1. `docs/diagnostico_etapa1.md`: por qué se reentrena (métricas de varias corridas mezcladas,
   InceptionV3 evaluado con un preprocesamiento distinto, energía acumulada, tiempos no comparables).
2. `docs/curacion_dataset_combinado.md`: cómo se construyó `cls_data_combined`
   (robot + celular, 8.816 imágenes, 297 Bad sintéticas solo en train).
3. `docs/hallazgos_particion.md`: **por qué no se entrena con `cls_data_combined` tal cual**
   (fuga temporal en el robot) y la confusión clase-fecha de 2025.

## Reglas que no se rompen

1. **Nunca subas imágenes, máscaras, pesos (`.pt`, `.pth`), CSV por imagen, manifiestos ni rutas
   del disco a git.** Las imágenes de Solinftec, Benton County y Donmatías están bajo acuerdos de
   confidencialidad, y sus productos derivados tampoco se pueden compartir. No modifiques
   `.gitignore` para permitirlas. Antes de cada commit ejecuta `git status` y confirma que solo hay
   archivos de `results/` (tablas agregadas, JSON de reportes), `docs/` o código.
2. No mires el contenido de las imágenes más allá de lo que hacen los scripts.
3. **No modifiques ni borres nada en `E:/experiments_binary/cls_data_combined`.** La
   re-partición escribe en una carpeta nueva.
4. No cambies el protocolo (épocas 25, paciencia 3, batch 32, lr 1e-4, semillas 42/123/2026) sin
   anotarlo en `results/BITACORA.md` con el motivo. Si falta memoria en la GPU, baja el batch a 16
   y anótalo.
5. Si algo falla, **no inventes números**: deja el error en la bitácora y sigue con el siguiente
   modelo o semilla.

## Datos

- Dataset combinado (origen): `E:/experiments_binary/cls_data_combined`
  (`train|val|test / Bad|Good`, con `manifiesto_combinado.csv` y `_excluidas/`).
- Dataset para entrenar (lo creas tú en el paso 2): `E:/experiments_binary/cls_data_grouped`.
  Conteos esperados según la simulación con el manifiesto (bins de 10 min, semilla 146):

  | | Robot Good | Robot Bad | Celular Good | Celular Bad | Total |
  |---|---|---|---|---|---|
  | train | 2.647 | 2.647 | 419 | 419 (297 sintéticas) | 6.132 |
  | val | 546 | 546 | 25 | 25 | 1.142 |
  | test | 534 | 534 | 25 | 25 | 1.118 |

  Si los conteos reales difieren, anótalo y continúa con los reales.

## Pasos

1. **Entorno** (Python 3.10, CUDA): `pip install -r requirements.txt`. Si
   `python -c "import torch; print(torch.cuda.is_available())"` imprime `False`, instala torch con
   CUDA (https://pytorch.org/get-started/locally/).
2. **Re-partición por grupos temporales** (minutos):
   ```
   python scripts/make_grouped_split.py --src E:/experiments_binary/cls_data_combined --dst E:/experiments_binary/cls_data_grouped --dry_run
   python scripts/make_grouped_split.py --src E:/experiments_binary/cls_data_combined --dst E:/experiments_binary/cls_data_grouped --link
   ```
   Copia `reporte_particion_por_grupos.json` a `results/audit/`. Comprueba que "Imagenes no
   encontradas en origen" sea 0 y que la fuga `<= 2 s` después sea ≈ 0 %.
3. **Auditorías** (unos minutos cada una):
   ```
   python scripts/audit_near_duplicates.py --data_dir E:/experiments_binary/cls_data_grouped --out results/audit
   python scripts/resolucion_por_clase.py --data_dir E:/experiments_binary/cls_data_grouped --out results/audit/resolucion_por_clase.csv
   ```
   Si aparecen pares casi idénticos entre particiones o una ALERTA de resolución, **no borres
   nada**: anótalo en la bitácora y continúa. En `RESUMEN.md` explica el posible atajo.
4. **Prueba corta**: `.\scripts\run_overnight.ps1 -Smoke`. Debe terminar sin errores para los 6 modelos.
5. **Corrida principal**: `scripts\iniciar_entrenamiento.cmd` (supervisor tolerante a fallos; ver
   README). Lánzalo con `explorer.exe` o desde el Explorador para que no dependa de la sesión del
   agente. Nunca lances una segunda corrida a mano sobre la misma carpeta de salida. Si se corta,
   relánzalo: salta lo terminado y reanuda lo incompleto. Avance en `E:\stage1_runs\ESTADO.txt`.
6. **Comparación opcional** (solo si sobra tiempo, semilla 42): la misma corrida sobre la partición
   con fuga, para cuantificar cuánto infla la exactitud.
   ```
   python stage1_iqa_benchmark.py train --data_dir E:/experiments_binary/cls_data_combined --out_dir E:/stage1_runs_split_original --seeds 42 --manifest E:/experiments_binary/cls_data_combined/manifiesto_combinado.csv
   python stage1_iqa_benchmark.py aggregate --out_dir E:/stage1_runs_split_original
   ```
   Copia sus tablas a `results/split_original/`.
7. **Informe** en `results/RESUMEN.md`:
   - Tabla 1 (media ± DE de 3 semillas) y comparación con los números actuales del manuscrito
     (`docs/diagnostico_etapa1.md`, §2).
   - Métricas por subgrupo con IC 95 % (bootstrap): robot 2024, robot 2025, celular (n = 50).
   - ¿Se reproduce el 97,4 % de Xception? ¿InceptionV3 sigue colapsando?
   - Diferencia val–test por modelo (más de 3 puntos es una señal de alerta).
   - Si se hizo el paso 6: diferencia de exactitud entre la partición con fuga y la partición por grupos.
   - Resultados de las auditorías (duplicados, resolución por clase).
   - Energía (kWh), CO₂ por época y ms por imagen por modelo.
   - Todo lo que falló o se desvió del protocolo.
8. **Commit y push** a la rama `resultados-<AAAAMMDD>` (no a `main`), solo con `results/`.
   Confirma con `git status` que no hay archivos prohibidos.

## Qué NO hacer

- No reentrenar las Etapas 2 y 3.
- No editar el manuscrito.
- No subir el dataset ni los manifiestos a ningún servicio externo.
