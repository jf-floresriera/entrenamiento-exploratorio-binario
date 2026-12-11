# Cómo reproducir la Etapa 1 en otro PC

Guía para repetir el reentrenamiento (6 modelos × 3 semillas) en cualquier PC con Windows y GPU NVIDIA
y obtener los mismos números. Las imágenes **no** están en este repositorio (acuerdos de
confidencialidad): hay que copiarlas aparte desde el disco del proyecto.

## 1. Qué se necesita

- Windows 10/11, GPU NVIDIA con ≥ 10 GB (Xception con batch 32 ocupa 9,1 GB) y driver reciente.
  Original: RTX 3060 12 GB, driver 610.60, i9-14900, 64 GB de RAM.
- Anaconda o Miniconda.
- Unos 25 GB libres **en un SSD** para el dataset y 2 GB para los pesos de salida. Desde un disco USB
  mecánico cada época tarda unas 5 veces más.
- La carpeta `cls_data_grouped` (8.392 imágenes) con `manifiesto_grouped.csv`.

## 2. Entorno exacto

```powershell
conda create -y -p C:\envs\stage1 python=3.10
C:\envs\stage1\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements-lock.txt
C:\envs\stage1\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`requirements-lock.txt` fija todas las versiones usadas: torch 2.11.0+cu128, torchvision 0.26.0,
timm 1.0.32, ultralytics 8.4.233, codecarbon 3.3.3, scikit-learn 1.7.2, numpy 2.2.6 y pandas 2.3.3.
`requirements.txt` solo da versiones mínimas.

## 3. Datos

1. Copia `cls_data_grouped` (incluido `manifiesto_grouped.csv`) a un SSD.
2. Verifica que la copia es idéntica byte a byte. Debe decir `faltan 0 | sobran 0 | sha distinto 0`:
   ```powershell
   C:\envs\stage1\python.exe scripts\verificar_copia.py D:/datos/cls_data_grouped D:/datos/cls_data_grouped/manifiesto_grouped.csv
   ```
   Si solo tienes `cls_data_combined`, la partición se regenera de forma determinista con
   `scripts/make_grouped_split.py` (ver README).

## 4. Configuración de rutas

Copia `scripts\config_local.ejemplo.cmd` como `scripts\config_local.cmd` y pon tus rutas. Git
ignora ese archivo, así cada PC tiene el suyo.

## 5. Ejecutar

```powershell
.\scripts\run_overnight.ps1 -Smoke -DataDir D:/datos/cls_data_grouped -OutDir D:/stage1_runs   # prueba de ~10 min
scripts\iniciar_entrenamiento.cmd                                                            # corrida completa
```

Para que continúe sola tras un reinicio, pon una copia de `scripts\iniciar_entrenamiento.cmd` en la
carpeta Inicio (`Win+R` → `shell:startup`). El supervisor la quita al terminar las 18 corridas, pero
solo si la copia se llama `stage1_iqa_entrenamiento.cmd`.

## 6. Qué garantiza la reproducibilidad

- Semillas fijas (42, 123, 2026) en Python, NumPy, PyTorch, CUDA y DataLoader, y cuDNN determinista.
  En la prueba, la misma época repetida dio los mismos valores hasta el cuarto decimal.
- Al reanudar tras un corte se restauran pesos, optimizador, scheduler y estados aleatorios
  (`resume.pt`). Tiempo y energía suman todos los tramos.
- Un YOLO incompleto se repite desde cero con la misma semilla.
- Cada sesión guarda en `<salida>\logs\` el `pip freeze`, el `nvidia-smi`, el commit de git y una copia
  exacta de `stage1_iqa_benchmark.py`.
- Protocolo: 25 épocas máx., paciencia 3, batch 32, AdamW lr 1e-4, checkpoint por máxima exactitud en
  validación. Toda desviación queda en `results/BITACORA.md`.

Con otra GPU o versión de driver los resultados pueden variar en el tercer decimal: cuDNN no garantiza
bits idénticos entre arquitecturas.

## 7. Dónde queda cada cosa

| Qué | Dónde | ¿En git? |
|---|---|---|
| Código | este repositorio | sí |
| Tablas agregadas, métricas por corrida e historiales | `results/` | sí (se suben solos tras cada corrida) |
| Bitácora y notas | `results/BITACORA.md`, `results/NOTAS.md` | sí |
| Pesos `.pt`, predicciones por imagen y logs completos | carpeta de salida (`E:\stage1_runs`) | **no** (confidencial / pesado) |
| Imágenes y manifiestos | disco del proyecto | **no** (confidencial) |
