@echo off
rem Copia este archivo como scripts\config_local.cmd (git lo ignora) y ajusta las rutas de ESTE PC.
rem Python del entorno creado segun REPRODUCIR.md
set "PY=C:\envs\stage1\python.exe"
rem Dataset particionado por grupos (train|val|test / Bad|Good) y su manifiesto
set "STAGE1_DATA_DIR=D:/datos/cls_data_grouped"
set "STAGE1_DATA_FALLBACK=D:/datos/cls_data_grouped"
set "STAGE1_MANIFEST=D:/datos/cls_data_grouped/manifiesto_grouped.csv"
rem Carpeta de salida (pesos, logs, metricas por imagen; NO va a git)
set "STAGE1_OUT_DIR=D:/stage1_runs"
rem Cache de pesos ImageNet
set "TORCH_HOME=C:\envs\cache\torch"
set "HF_HOME=C:\envs\cache\hf"
