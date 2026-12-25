[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('esp32s3', 'esp32')]
    [string]$Target,

    [Parameter(Mandatory = $true)]
    [string]$Port,

    [int]$Seed = 42,

    [int]$Baud = 921600,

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
if ($Seed -lt 0) {
    throw 'Seed must be a non-negative integer.'
}
if ($Baud -le 0) {
    throw 'Baud must be a positive integer.'
}

# ESP-IDF and idf.py both write progress notes to stderr.  PowerShell 5.1 turns
# native stderr into a NativeCommandError, which would abort under 'Stop', so
# native calls run with 'Continue' and their exit codes are checked explicitly.
function Invoke-Native {
    param([string[]]$Arguments)
    $Saved = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & idf.py @Arguments
    $Code = $LASTEXITCODE
    $ErrorActionPreference = $Saved
    if ($Code -ne 0) {
        throw "idf.py $($Arguments -join ' ') failed (exit $Code)."
    }
}

$FirmwareDir = $PSScriptRoot
$RepoRoot = (Resolve-Path (Join-Path $FirmwareDir '../..')).Path
$Required = @((Join-Path $RepoRoot 'har6/results/scalers.json'))
foreach ($Variant in @('baseline', 'improved')) {
    foreach ($Model in @('dws_cnn', 'res_se_cnn', 'cnn_gru', 'dilated_tcn', 'ms_dws_tcn')) {
        $Required += (Join-Path $RepoRoot "har6/results/runs/$Variant/$Model/seed$Seed/int8.tflite")
    }
}
$Missing = @($Required | Where-Object { !(Test-Path $_) })
if ($Missing.Count -gt 0) {
    throw "Missing required firmware artifacts:`n$($Missing -join "`n")"
}

$Saved = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
. (Join-Path $IdfPath 'export.ps1')
$ExportExit = $LASTEXITCODE
$ErrorActionPreference = $Saved
if ($ExportExit -ne 0) { throw 'ESP-IDF export failed.' }
if (!(Get-Command idf.py -ErrorAction SilentlyContinue)) {
    throw 'idf.py not found after sourcing ESP-IDF export.ps1.'
}

# One build directory and one sdkconfig per target/seed, so several seeds can be
# built and kept side by side without re-running set-target.
$BuildDir = Join-Path $FirmwareDir "build-$Target-seed$Seed"
$SdkConfig = Join-Path $BuildDir 'sdkconfig'
$Defines = @('-D', "HAR6_SEED=$Seed", '-D', "HAR6_BAUD=$Baud", '-D', "SDKCONFIG=$SdkConfig")

Push-Location $FirmwareDir
try {
    Invoke-Native (@('-B', $BuildDir) + $Defines + @('set-target', $Target))
    Invoke-Native (@('-B', $BuildDir) + $Defines + @('build'))
    Invoke-Native @('-B', $BuildDir, '-p', $Port, '-b', '460800', 'flash')
    if ($Monitor) {
        Invoke-Native @('-B', $BuildDir, '-p', $Port, 'monitor')
    }
}
finally {
    Pop-Location
}
