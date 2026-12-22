# Figura 4 (Etapa 3): matrices a nivel de lesión

Fecha: 21-dic-2026.

## Qué cambió

1. **Cifras.** Las matrices de confusión de la Figura 4 que estaban en el manuscrito no coincidían con
   los resultados guardados de la Etapa 3 ni con la Tabla S6 del material suplementario. Ejemplos:

   | Modelo | Figura anterior | `etapa3.json` y Tabla S6 |
   |---|---|---|
   | U-Net-ResNet34-SVM | 358 correctas (exactitud 0,450) | 404 correctas (exactitud 0,508) |
   | U-Net-ResNet34-XGBoost | 244 / 205 / 156 | 245 / 204 / 156 (exactitud 0,761) |

   La figura nueva lee las matrices de `results/etapa3/etapa3.json` (`principal_30img`): 30 imágenes de
   prueba, 795 lesiones de referencia (261 mancha de asfalto, 303 roya común, 231 gusano cogollero).
2. **Lesiones no detectadas.** Se agrega la columna `Undet.`: lesiones de referencia sin píxeles
   predichos. Antes se sumaban dentro de la columna TS. Con ella salen los porcentajes de no detección
   de la Tabla S6 (63,0 % ResNet34, 43,4 % ResNet50, 63,9 % EfficientNet-B3, 52,2 % DenseNet121).
3. **Textos superpuestos.** La letra de cada panel va a la izquierda de la celda y el título centrado.
   El script revisa todos los textos y falla si alguno se superpone con otro.

Las curvas de entrenamiento y validación no cambian.

## Comprobación

Para cada modelo, la exactitud, el recall por clase y el porcentaje de lesiones no detectadas que salen
de las matrices son los de la Tabla S6.

## Reproducir

```
python scripts/figura4_etapa3.py
```

Salida en `results/figuras/Figure4_stage3_lesion_level.{png,pdf}` (y TIFF y SVG, que no se suben).

## Cambios de texto que acompañan la figura

- Sección 3.1.3: "244 tar spot, 205 common rust" → "245 tar spot, 204 common rust".
- Leyenda de la Figura 4: "test set of 14 images" → "30 images", y definición de `Undet.`.
