@echo off
rem Lanza (o reanuda) la corrida principal de la Etapa 1.
rem Una copia de este archivo se pone en la carpeta Inicio de Windows: tras un reinicio,
rem al iniciar sesion, el entrenamiento continua solo. Lanzarlo dos veces no hace dano
rem (el supervisor tiene candado de instancia unica).
rem
rem En OTRO PC: copia scripts\config_local.ejemplo.cmd a scripts\config_local.cmd y
rem ajusta las rutas (Python, datos, salida). Ver REPRODUCIR.md.
chcp 65001 >nul
title Etapa 1 IQA - entrenamiento (NO CERRAR)

rem ---- valores de este PC (BIOCOMPU3); config_local.cmd los reemplaza ----
set "REPO=E:\entrenamiento-exploratorio-binario"
set "PY=E:\envs\stage1\python.exe"
set "TORCH_HOME=E:\envs\cache\torch"
set "HF_HOME=E:\envs\cache\hf"
if exist "%~dp0config_local.cmd" (
    set "REPO=%~dp0.."
    call "%~dp0config_local.cmd"
)
set "PYTHONUNBUFFERED=1"
set "PYTHONIOENCODING=utf-8"

:esperar
if exist "%PY%" if exist "%REPO%\scripts\supervisor.py" goto lanzar
echo [%date% %time%] Esperando el disco con Python y el repositorio ... (reintento en 30 s)
timeout /t 30 /nobreak >nul
goto esperar

:lanzar
cd /d "%REPO%"
start "Etapa 1 IQA - avance" powershell -NoProfile -ExecutionPolicy Bypass -File "%REPO%\scripts\ver_avance.ps1"
"%PY%" -u "%REPO%\scripts\supervisor.py"
echo.
echo Supervisor terminado (codigo %errorlevel%). Revisa ESTADO.txt en la carpeta de salida.
pause
