# Bitácora — reentrenamiento Etapa 1 (10-dic-2026)

## Entorno
- PC: NVIDIA GeForce RTX 3060 (12 GB), driver 610.60. Datos en disco externo USB (Seagate Expansion HDD, E:).
- El Python base de Anaconda tenía `typing_extensions` roto (no importaba torch). Se creó un entorno
  nuevo en `E:\envs\stage1` (Python 3.10.22) para no ocupar espacio en C: ni tocar los entornos existentes.
- torch 2.11.0+cu128, torchvision 0.26.0, timm 1.0.32, ultralytics 8.4.233, codecarbon 3.3.3.
  `torch.cuda.is_available()` = True.
- Cachés de pesos preentrenados en `E:\envs\cache` (TORCH_HOME, HF_HOME).

## Partición por grupos (`make_grouped_split.py`, bins de 10 min, semilla elegida 146)
- Imágenes no encontradas en origen: **0**. Enlaces duros (`--link`); el dataset original no se modificó.
- Conteos reales = esperados: train 6.132 / val 1.142 / test 1.118 (73,1 / 13,6 / 13,3 %); 424 imágenes
  del robot excluidas para balancear; 226 grupos del robot.
- Fuga del robot (val/test con imagen de train a ≤ 2 s): antes 69,6 % / 67,6 % → después **0,1 % / 0,1 %**.
  A ≤ 60 s: 9,5 % / 8,9 %; a ≤ 5 min: 59,7 % / 57,1 % (bordes de ventana, ver docs/hallazgos_particion.md).

## Auditorías
- **Duplicados casi idénticos** (pHash, Hamming ≤ 4): 0 duplicados exactos entre particiones;
  **142 pares casi idénticos entre particiones** (train–val 62, train–test 56, val–test 24).
  Solo implican **7 imágenes únicas de val y 7 de test**. 141 de 142 pares son Bad–Bad y la mayoría
  (66 + 11 + 16) unen fechas distintas, incluso 2024 con 2025, lo que sugiere cuadros degradados
  (oscuros/uniformes) con pHash parecido más que la misma escena. 1 par Good–Good de celular.
  No se borró nada. El efecto máximo posible sobre la exactitud de test es ~7/1.118 ≈ 0,6 puntos.
  El CSV por imagen (`cross_split_pairs.csv`) queda solo en local (excluido de git).
- **Resolución por clase**: sin atajo por resolución. Robot 2024: todo 4208×3120 (Bad 1.823 / Good 1.913);
  robot 2025: todo 640×480 (Bad 1.904 / Good 1.814); celular mayoritariamente 4032×3024 en ambas clases.
  La confusión clase–fecha de 2025 (docs/hallazgos_particion.md §2) sigue vigente; no es de resolución.

## Prueba corta (`run_overnight.ps1 -Smoke`)
- Los 6 modelos entrenaron, se evaluaron y se agregaron sin errores (≈ 9 min). Las métricas del smoke
  (20 imágenes de test) no tienen valor y no se reportan.

## Corrida principal
- Lanzada 10-dic-2026 19:01 en una ventana de PowerShell visible (`E:\stage1_runs\lanzar_corrida.ps1`).

## 11-dic-2026 — por qué se cortó la corrida del 10-dic y qué se cambió
- La corrida de las 19:01 murió a las 20:03, al empezar Xception semilla 42, sin dejar error: la salida de
  Python iba con buffer y el proceso dependía de la sesión del agente. No hubo reinicio del PC (visor de eventos).
- A las 21:04 y 21:05 se lanzaron **dos corridas simultáneas** sobre `E:\stage1_runs`; ambas murieron.
- Terminadas y válidas (se conservan): resnet50, densenet201 e inceptionv3 con semilla 42 (3/18).
- Prueba de memoria: Xception con batch 32 a 299 px ocupa 9,1 GB de 12 GB → **se mantiene batch 32 del
  protocolo** (ayer se había bajado a 16 sin anotarlo; esa corrida no terminó y no se usa).
- Nuevo `scripts/supervisor.py` + `scripts/iniciar_entrenamiento.cmd`: un subproceso por corrida, reintentos,
  candado de instancia única, PC despierto, arranque automático al iniciar sesión, logs sin buffer.
- `stage1_iqa_benchmark.py`: al reanudar, energía y tiempo suman todos los tramos (antes solo el último);
  `metrics.json` se escribe de forma atómica; YOLO incompleto se repite desde cero con la misma semilla.
- Pesos ImageNet descargados a `E:\envs\cache\torch` para no depender de internet tras un reinicio.
- 2026-12-11 08:21:06 — Supervisor iniciado: 3/18 corridas terminadas.
- 2026-12-11 08:29:00 — Supervisor iniciado: 3/18 corridas terminadas.
- 2026-12-11 18:34:36 — Corrida principal completa (18/18). Tablas en results/.

## 21-dic-2026 — Figura 4 de la Etapa 3
- Las matrices de la Figura 4 del manuscrito no coincidían con `etapa3.json` ni con la Tabla S6
  (p. ej., SVM 0,450 en la figura frente a 0,508 en la tabla). Se rehízo la figura desde
  `results/etapa3/etapa3.json` con la columna de lesiones no detectadas y sin textos superpuestos.
  Detalle en `docs/figura4_etapa3.md`. Script: `scripts/figura4_etapa3.py`.
