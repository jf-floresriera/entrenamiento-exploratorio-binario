# Ventana de monitoreo: muestra el avance, la GPU y las ultimas lineas del log cada 30 s.
# Solo lee archivos; cerrarla no afecta al entrenamiento.
param([string]$OutDir = "E:\stage1_runs")
$Host.UI.RawUI.WindowTitle = "Etapa 1 IQA - avance (se puede cerrar)"
while ($true) {
    Clear-Host
    if (Test-Path "$OutDir\ESTADO.txt") { Get-Content "$OutDir\ESTADO.txt" -Encoding utf8 }
    else { "Aun no hay ESTADO.txt en $OutDir" }
    ""
    "GPU:"
    nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw --format=csv,noheader
    ""
    "Ultimas lineas del supervisor:"
    if (Test-Path "$OutDir\logs\supervisor.log") { Get-Content "$OutDir\logs\supervisor.log" -Tail 8 -Encoding utf8 }
    if (Test-Path "$OutDir\COMPLETADO.txt") { ""; ">>> CORRIDA COMPLETA <<<"; Get-Content "$OutDir\COMPLETADO.txt" }
    ""
    "(se actualiza cada 30 s; cerrar esta ventana NO detiene el entrenamiento)"
    Start-Sleep -Seconds 30
}
