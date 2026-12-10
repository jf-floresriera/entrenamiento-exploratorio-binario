# Entrenamiento exploratorio binario — Etapa 1 (IQA Good/Bad)

Reentrenamiento reproducible de la Etapa 1 (evaluación automática de calidad de imagen) del
manuscrito *From Field to Pixel* (maíz: mancha de asfalto, roya común y gusano cogollero).
Seis arquitecturas (ResNet50, DenseNet201, InceptionV3, Xception, YOLOv8n-cls y YOLO11n-cls) × 3
semillas (42, 123, 2026), con el mismo preprocesamiento en entrenamiento y evaluación.

**Este repositorio no contiene datos.** Las imágenes (Solinftec, Benton County, Donmatías y
celulares) se quedan en el PC de entrenamiento; `.gitignore` bloquea imágenes, pesos y salidas
por imagen.

## Contenido

| Archivo | Qué hace |
|---|---|
| `AGENTS.md` / `CLAUDE.md` | Instrucciones paso a paso para un agente que ejecuta todo durante la noche |
| `docs/diagnostico_etapa1.md` | Por qué se reentrena: métricas mezcladas, error de InceptionV3, energía, tiempos |
| `stage1_iqa_benchmark.py` | Entrena, evalúa y genera la Tabla 1 (media ± DE) y la Tabla S2 |
| `scripts/audit_near_duplicates.py` | Busca imágenes iguales o casi iguales entre train, val y test |
| `scripts/run_overnight.ps1` | Corrida nocturna en Windows; copia a `results/` solo las tablas agregadas |
| `results/` | Donde quedan las tablas, los historiales y el resumen de la corrida |

## Uso rápido (Windows)

```powershell
pip install -r requirements.txt
python scripts/audit_near_duplicates.py --data_dir F:/experiments_binary/cls_data_combined --out results/audit
.\scripts\run_overnight.ps1 -Smoke
.\scripts\run_overnight.ps1 -PhonePattern "<regex de fotos de celular>"
```

Para dejarlo a un agente de programación en el PC con Windows: clona el repositorio
y pídele *"Sigue AGENTS.md"*.
