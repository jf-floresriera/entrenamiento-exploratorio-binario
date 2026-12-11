# Notas de la corrida nocturna — Etapa 1 (10-dic-2026)

(Resumen final de tiempos, problemas y cambios: se completa al terminar la corrida. Detalle en BITACORA.md.)

## Hiperparámetros: qué coincide con el artículo y qué no

Se usó `stage1_iqa_benchmark.py` tal como está en el repositorio, sin cambios de protocolo.

- **Igual que el artículo:** 6 modelos preentrenados en ImageNet, AdamW, lr 1e-4, batch 32,
  25 épocas máx., early stopping con paciencia 3, semillas 42 / 123 / 2026.
- **Diferente a propósito** (corrige los errores de docs/diagnostico_etapa1.md): resolución nativa por
  arquitectura (224 para ResNet/DenseNet/YOLO; 299 para Inception/Xception), checkpoint por máxima val
  accuracy para los 6, YOLO con AdamW lr 1e-4 sin warm-up ni aumentos fotométricos, solo aumentos
  geométricos (flip horizontal, rotación ±10°), InceptionV3 con `transform_input=True` en train y test,
  CodeCarbon nuevo por corrida, partición por grupos temporales.
- **No mencionado en el artículo — decidir:** las 4 CNN usan `weight_decay=1e-4` y
  `ReduceLROnPlateau(factor=0.5, patience=1)` sobre val accuracy (los YOLO mantienen lr fijo).
  Si el artículo original no usaba scheduler, hay que declararlo en §2.5 o reentrenar sin él.
  No se cambió para no invalidar la corrida en curso.
