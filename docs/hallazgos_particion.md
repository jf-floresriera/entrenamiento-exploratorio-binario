# Hallazgos sobre la partición de `cls_data_combined` (10-dic-2026)

Análisis hecho solo con `manifiesto_combinado.csv`, `cambios_06.csv` y `duplicados_exactos.csv`,
sin abrir imágenes.

## 1. Fuga temporal en el robot (crítico)

El robot dispara varias cámaras (CamOne–CamFour) casi a la vez, y en modo continuo toma cuadros
cada pocos segundos. La partición de `cls_data_combined` heredó la división por imagen de
`cls_data_balanced`, y además el reajuste a 70/15/15 pasó 162 imágenes de train a val/test al azar.
La hora de captura está en el nombre de cada archivo. Imágenes del robot en val/test que tienen
una imagen de **train** tomada a menos de:

| | ≤ 2 s | ≤ 10 s | ≤ 60 s | ≤ 5 min |
|---|---|---|---|---|
| val (1.272) | 69,6 % | 89,2 % | 97,6 % | 99,7 % |
| test (1.272) | 67,6 % | 88,3 % | 98,2 % | 99,8 % |

Dos de cada tres imágenes de test tienen en train una captura de la misma escena tomada en el
mismo par de segundos. Las métricas de test miden, en buena parte, memoria y no generalización.
Esto explica probablemente el 97,4 % de Xception y responde de frente al comentario del profesor
sobre la partición *group-aware*.

**Corrección:** `scripts/make_grouped_split.py` agrupa el robot en ventanas fijas de 10 minutos
(226 grupos) y reparte grupos completos con `StratifiedGroupKFold`. Después iguala Good = Bad en
cada partición. Resultado simulado con el manifiesto:

| | ≤ 2 s | ≤ 10 s | ≤ 60 s | ≤ 5 min |
|---|---|---|---|---|
| val | 0,1 % | 0,6 % | 9,5 % | 59,7 % |
| test | 0,1 % | 0,8 % | 8,9 % | 57,1 % |

Totales: 6.132 / 1.142 / 1.118 (73,1 / 13,6 / 13,3 %), con 424 imágenes del robot fuera para
balancear. La proximidad residual a ≤ 5 min se da en los bordes de las ventanas; con ventanas de
30 min baja al 3 % a ≤ 60 s, pero el balance de clases se deteriora. Hay que declararlo en el texto.

## 2. Clase confundida con la fecha en 2025 (importante)

| Fecha (robot 2025) | Bad | Good |
|---|---|---|
| 2025-07-10 | 1.042 | 0 |
| 2025-07-11 | 993 | 0 |
| 2025-07-14 | 6 | 0 |
| 2025-07-22 | 0 | 1.909 |

En 2025, todas las Bad salen de unas misiones y todas las Good de otra. El modelo puede separar
las clases aprendiendo la misión (luz del día, estado del cultivo, modo de captura o resolución)
en vez de la calidad. En 2024 las dos clases sí aparecen en las mismas fechas.

**Qué hacer:**
- Reportar las métricas por separado para el robot 2024 y el robot 2025 (el script lo hace con
  `--manifest`). Si el 2025 da cerca del 100 % y el 2024 bastante menos, la diferencia la explica
  la misión.
- Ejecutar `scripts/resolucion_por_clase.py`. Si las Bad de 2025 son de 640×480 y las Good de
  3840×2880, decláralo como limitación o, mejor, agrega Good del modo continuo y Bad del modo
  Stop-and-Go si existen.
- Declarar la limitación en la Discusión.

## 3. Lo que está bien

- Las 297 sintéticas están todas en train, salen de 297 imágenes Good distintas y todas sus
  imágenes de origen están en train del celular. No hay fuga por síntesis.
- Val y test del celular son solo imágenes reales, divididas por grupos pHash.
- Los 34 duplicados exactos del robot se quitaron. Cuando cruzaban particiones se conservó la copia
  de val/test.

## 4. Pendientes del reporte de curación que siguen abiertos

- Test del celular pequeño (n = 50): reportar con IC 95 % (el script lo calcula por bootstrap).
- Experimento de robustez sugerido: entrenar solo con robot y evaluar en el celular, y compararlo
  con el modelo combinado.
- Explicar la diferencia 5.528 frente a 5.526 en el train del artículo anterior.
