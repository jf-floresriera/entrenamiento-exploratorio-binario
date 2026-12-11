# Corrida nocturna de la Etapa 1 (Windows PowerShell).
# Uso:
#   .\scripts\run_overnight.ps1 -Smoke
#   .\scripts\run_overnight.ps1 -OutDir E:/stage1_runs
# Antes: en Configuracion > Energia, pon "Suspender: Nunca" para que el PC no se duerma.
param(
    [string]$DataDir = "E:/experiments_binary/cls_data_grouped",
    [string]$OutDir = "E:/stage1_runs",
    [string]$Manifest = "E:/experiments_binary/cls_data_grouped/manifiesto_grouped.csv",
    [string]$PhonePattern = "",
    [string[]]$BatchOverride = @(),
    [switch]$Smoke
)
$ErrorActionPreference = "Continue"
$Repo = Split-Path -Parent $PSScriptRoot
Set-Location $Repo
$stamp = Get-Date -Format "yyyyMMdd_HHmm"
if ($Smoke) { $OutDir = "$OutDir" + "_smoke" }
New-Item -ItemType Directory -Force -Path $OutDir, "results" | Out-Null
$log = Join-Path $OutDir "overnight_$stamp.log"

$pyArgs = @("stage1_iqa_benchmark.py", "train", "--data_dir", $DataDir, "--out_dir", $OutDir)
if ($Manifest -and (Test-Path $Manifest)) { $pyArgs += @("--manifest", $Manifest) }
if ($PhonePattern) { $pyArgs += @("--phone_pattern", $PhonePattern) }
if ($Smoke) { $pyArgs += "--smoke" }
if ($BatchOverride.Count -gt 0) { $pyArgs += "--batch_override"; $pyArgs += $BatchOverride }

"[$(Get-Date)] inicio: python $($pyArgs -join ' ')" | Tee-Object -FilePath $log -Append
python @pyArgs 2>&1 | Tee-Object -FilePath $log -Append
"[$(Get-Date)] fin del entrenamiento (codigo $LASTEXITCODE)" | Tee-Object -FilePath $log -Append

python stage1_iqa_benchmark.py aggregate --out_dir $OutDir 2>&1 | Tee-Object -FilePath $log -Append

if (-not $Smoke) {
    # Copiar a results/ SOLO tablas agregadas e historiales (sin imagenes, pesos ni rutas por imagen)
    foreach ($f in "Table1_for_manuscript.csv", "Table1_mean_SD.csv", "TableS2_per_run.csv",
                   "Figure2_confusion_matrices_by_seed.json") {
        if (Test-Path "$OutDir/$f") { Copy-Item "$OutDir/$f" "results/$f" -Force }
    }
    New-Item -ItemType Directory -Force -Path "results/histories" | Out-Null
    Get-ChildItem $OutDir -Directory -Filter "*_seed*" | ForEach-Object {
        if (Test-Path "$($_.FullName)/history.csv") {
            Copy-Item "$($_.FullName)/history.csv" "results/histories/$($_.Name).csv" -Force
        }
    }
}
"[$(Get-Date)] listo. Log: $log" | Tee-Object -FilePath $log -Append
