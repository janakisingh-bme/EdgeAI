[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('esp32s3', 'esp32')]
    [string]$Target,

    [Parameter(Mandatory = $true)]
    [string]$Port,

    [string]$IdfPath = $env:IDF_PATH,
    [switch]$Monitor
)

$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($IdfPath) -or !(Test-Path (Join-Path $IdfPath 'export.ps1'))) {
    throw "ESP-IDF not found. Set IDF_PATH or pass -IdfPath to your ESP-IDF v6.1 directory."
}
if (!(Get-Command python -ErrorAction SilentlyContinue)) {
    throw 'Python is not on PATH. Activate the ESP-IDF Python environment first.'
}

$FirmwareDir = $PSScriptRoot
$RepoRoot = (Resolve-Path (Join-Path $FirmwareDir '../..')).Path
$Required = @(
    (Join-Path $RepoRoot 'har6/results/scalers.json'),
    (Join-Path $RepoRoot 'har6/results/runs/baseline/dws_cnn/seed42/int8.tflite'),
    (Join-Path $RepoRoot 'har6/results/runs/improved/dws_cnn/seed42/int8.tflite'),
    (Join-Path $RepoRoot 'har6/results/runs/baseline/res_se_cnn/seed42/int8.tflite'),
    (Join-Path $RepoRoot 'har6/results/runs/improved/res_se_cnn/seed42/int8.tflite'),
    (Join-Path $RepoRoot 'har6/results/runs/baseline/cnn_gru/seed42/int8.tflite'),
    (Join-Path $RepoRoot 'har6/results/runs/improved/cnn_gru/seed42/int8.tflite'),
    (Join-Path $RepoRoot 'har6/results/runs/baseline/dilated_tcn/seed42/int8.tflite'),
    (Join-Path $RepoRoot 'har6/results/runs/improved/dilated_tcn/seed42/int8.tflite'),
    (Join-Path $RepoRoot 'har6/results/runs/baseline/ms_dws_tcn/seed42/int8.tflite'),
    (Join-Path $RepoRoot 'har6/results/runs/improved/ms_dws_tcn/seed42/int8.tflite')
)
$Missing = @($Required | Where-Object { !(Test-Path $_) })
if ($Missing.Count -gt 0) {
    throw "Missing required firmware artifacts:`n$($Missing -join "`n")"
}

. (Join-Path $IdfPath 'export.ps1')
if ($LASTEXITCODE -ne 0) { throw 'ESP-IDF export failed.' }
$IdfPy = Get-Command idf.py -ErrorAction SilentlyContinue
if (!$IdfPy) { throw 'idf.py not found after sourcing ESP-IDF export.ps1.' }

$BuildDir = Join-Path $FirmwareDir "build-$Target"
Push-Location $FirmwareDir
try {
    & idf.py -B $BuildDir set-target $Target
    if ($LASTEXITCODE -ne 0) { throw "idf.py set-target $Target failed." }
    & idf.py -B $BuildDir build
    if ($LASTEXITCODE -ne 0) { throw "idf.py build for $Target failed." }
    & idf.py -B $BuildDir -p $Port -b 460800 flash
    if ($LASTEXITCODE -ne 0) { throw "Flash to $Port failed." }
    if ($Monitor) {
        & idf.py -B $BuildDir -p $Port monitor
        if ($LASTEXITCODE -ne 0) { throw 'idf.py monitor failed.' }
    }
}
finally {
    Pop-Location
}
