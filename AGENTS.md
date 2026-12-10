# Instrucciones para el agente (PC Windows con GPU)

Eres un agente que va a ejecutar, durante la noche y sin supervisión, el reentrenamiento
de la **Etapa 1 (IQA binario Good/Bad)** del manuscrito
*"From Field to Pixel: A Deep Learning Pipeline for Automated Image Curation, Leaf
Segmentation, and Quantification of Disease and Pest Damage in Maize"*.

Lee primero `docs/diagnostico_etapa1.md`: explica por qué se reentrena (métricas de varias
corridas mezcladas en la Tabla 1, InceptionV3 evaluado con un preprocesamiento distinto al del
entrenamiento, energía acumulada entre modelos, tiempos de inferencia no comparables).

## Reglas que no se rompen

1. **Nunca subas imágenes, máscaras, pesos (`.pt`, `.pth`), CSV por imagen ni rutas del disco
   a git.** Las imágenes de Solinftec, Benton County y Donmatías están bajo acuerdos de
   confidencialidad, y los productos derivados de ellas tampoco se pueden compartir. El
   `.gitignore` ya las bloquea; no lo modifiques para permitirlas. Antes de cada commit
   ejecuta `git status` y confirma que solo hay archivos de `results/`, `docs/` o código.
2. **No mires el contenido de las imágenes** más allá de lo que el script necesita. Puedes
   listar nombres de archivo y contar.
3. No cambies los hiperparámetros del protocolo (épocas 25, paciencia 3, batch 32,
   lr 1e-4, semillas 42/123/2026) sin anotarlo en `results/BITACORA.md` con el motivo.
4. Si algo falla, **no inventes números**: deja el error en la bitácora y sigue con el
   siguiente modelo o semilla.

## Datos

- Dataset final: `F:/experiments_binary/cls_data_combined` con `train/`, `val/`, `test/`, cada
  uno con `Bad/` y `Good/`. Conteos esperados (de la captura del autor):

  | | Solinftec Good | Solinftec Bad | Phone Good | Phone Bad | Total |
  |---|---|---|---|---|---|
  | train | 2.667 | 2.667 | 419 | 419 (297 sintéticas) | 6.172 |
  | val | 636 | 636 | 25 | 25 | 1.322 |
  | test | 636 | 636 | 25 | 25 | 1.322 |
  | total | 3.939 | 3.939 | 469 | 469 | 8.816 |

  Si los conteos reales no coinciden, anótalo en la bitácora y continúa con los reales.
  Si la ruta es otra, pregúntale al autor o búscala en `F:/`.

## Pasos

1. **Entorno** (Python 3.10, CUDA): `pip install -r requirements.txt`. Instala torch con
   CUDA si `python -c "import torch; print(torch.cuda.is_available())"` imprime `False`
   (ver https://pytorch.org/get-started/locally/).
2. **Auditoría antes de entrenar** (unos minutos):
   `python scripts/audit_near_duplicates.py --data_dir F:/experiments_binary/cls_data_combined --out results/audit`
   Busca imágenes casi idénticas entre train, val y test (incluidas las sintéticas
   generadas a partir de una imagen de val o test). Si encuentra pares entre particiones,
   **no borres nada**: deja el resumen en la bitácora y continúa.
3. **Separador de celular**: mira los nombres de archivo de `test/Good` y `test/Bad` y elige
   una expresión regular que identifique las fotos de celular (por ejemplo `(?i)whatsapp|img_|phone`).
   Compruébala contando: debe dar 25 + 25 en test. Úsala como `--phone_pattern`.
4. **Prueba corta**: `scripts/run_overnight.ps1 -Smoke` (o el comando `--smoke`). Debe
   terminar sin errores para los 6 modelos.
5. **Corrida completa**: `scripts/run_overnight.ps1 -PhonePattern "<regex>"`.
   Son unas 13–15 h en una NVIDIA T1000. Si se corta, vuelve a lanzarla: salta las corridas
   que ya tienen `metrics.json`.
6. **Tablas**: el script de la noche ya ejecuta `aggregate` y copia a `results/` solo los
   archivos agregados (sin rutas ni imágenes).
7. **Informe** en `results/RESUMEN.md`:
   - Tabla 1 (media ± DE) y comparación con los números del manuscrito actual (están en
     `docs/diagnostico_etapa1.md`, §2).
   - ¿Se reproduce el 97,4 % de Xception? ¿InceptionV3 sigue colapsando?
   - Diferencia entre val y test por modelo (más de 3 puntos es una señal de alerta).
   - Métricas separadas de robot y de celular.
   - Energía (kWh), CO₂ por época y ms por imagen por modelo.
   - Todo lo que falló o se desvió del protocolo.
8. **Commit y push** a la rama `resultados-<fecha>` (no a `main`) con solo `results/`.
   Confirma con `git status` que no hay archivos prohibidos.

## Qué NO hacer

- No reentrenar las Etapas 2 y 3.
- No editar el manuscrito.
- No subir el dataset a ningún servicio externo.
