# Entrenamiento exploratorio binario — Etapa 1 (IQA Good/Bad)

Reentrenamiento reproducible de la Etapa 1 (evaluación automática de calidad de imagen) del
manuscrito *From Field to Pixel* (maíz: mancha de asfalto, roya común y gusano cogollero).
Seis arquitecturas (ResNet50, DenseNet201, InceptionV3, Xception, YOLOv8n-cls y YOLO11n-cls) × 3
semillas (42, 123, 2026), con el mismo preprocesamiento en entrenamiento y evaluación.

**Este repositorio no contiene datos.** Las imágenes (Solinftec, Benton County, Donmatías y
celulares) se quedan en el PC de entrenamiento; `.gitignore` bloquea imágenes, pesos y salidas
por imagen.

## Resultados (11-dic-2026, 18/18 corridas)

- **Resumen completo con referencias APA:** [`results/RESUMEN.md`](results/RESUMEN.md)
- **Presentación interactiva:** [`results/presentacion/index.html`](results/presentacion/index.html).
  Descárguela y ábrala en el navegador; se navega con flechas, rueda del ratón o botones, y la tecla F activa la pantalla completa.
  Se regenera con `python scripts/generar_presentacion.py`.

## Contenido

| Archivo | Qué hace |
|---|---|
| `AGENTS.md` / `CLAUDE.md` | Instrucciones paso a paso para un agente que ejecuta todo durante la noche |
| `docs/diagnostico_etapa1.md` | Por qué se reentrena: métricas mezcladas, error de InceptionV3, energía, tiempos |
| `docs/curacion_dataset_combinado.md` | Cómo se construyó el dataset combinado robot + celular (8.816 imágenes) |
| `docs/hallazgos_particion.md` | Fuga temporal en el robot y confusión clase-fecha en 2025 |
| `scripts/make_grouped_split.py` | Re-partición del robot por ventanas de 10 min (sin fuga) a partir del manifiesto |
| `scripts/resolucion_por_clase.py` | Detecta si la resolución delata la clase (posible atajo) |
| `stage1_iqa_benchmark.py` | Entrena, evalúa y genera la Tabla 1 (media ± DE) y la Tabla S2 |
| `scripts/audit_near_duplicates.py` | Busca imágenes iguales o casi iguales entre train, val y test |
| `scripts/run_overnight.ps1` | Corrida nocturna en Windows; copia a `results/` solo las tablas agregadas |
| `results/` | Donde quedan las tablas, los historiales y el resumen de la corrida |

## Uso rápido (Windows)

```powershell
pip install -r requirements.txt
python scripts/make_grouped_split.py --src E:/experiments_binary/cls_data_combined --dst E:/experiments_binary/cls_data_grouped --link
python scripts/audit_near_duplicates.py --data_dir E:/experiments_binary/cls_data_grouped --out results/audit
python scripts/resolucion_por_clase.py --data_dir E:/experiments_binary/cls_data_grouped
.\scripts\run_overnight.ps1 -Smoke
scripts\iniciar_entrenamiento.cmd      # corrida principal tolerante a fallos (ver abajo)
```

## Corrida principal tolerante a fallos

`scripts\iniciar_entrenamiento.cmd` abre dos ventanas: la del supervisor (no cerrar) y una de
avance (se puede cerrar). `scripts\supervisor.py`:

- lanza cada modelo × semilla en un subproceso propio y reintenta hasta 3 veces si falla;
- las CNN reanudan desde la última época (`resume.pt` guarda pesos, optimizador, scheduler y
  estados de los generadores aleatorios), sumando tiempo y energía de todos los tramos; los YOLO
  se repiten desde cero (tardan minutos);
- si falta memoria de GPU baja ese modelo a batch 16 y lo anota en `results/BITACORA.md`;
- tiene candado de instancia única (lanzarlo dos veces no hace daño) y mantiene el PC despierto;
- espera a que el disco `E:` y la GPU estén disponibles;
- deja `E:\stage1_runs\ESTADO.txt`, logs por corrida en `E:\stage1_runs\logs\` y una copia del
  código y del `pip freeze` usados.

Una copia del `.cmd` está en la carpeta Inicio de Windows: **si el PC se reinicia, al iniciar
sesión el entrenamiento continúa solo**. Al completar las 18 corridas se agregan las tablas, se
copian a `results/` y se quita ese arranque automático. Si el PC se apaga, basta con encenderlo,
iniciar sesión (o hacer doble clic en el `.cmd`).

Para dejarlo a un agente de programación en el PC con Windows: clona el repositorio
y pídele *"Sigue AGENTS.md"*.
