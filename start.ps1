param(
    [switch]$NoBrowser,
    [switch]$Load
)

$ErrorActionPreference = 'Stop'
$projectDir = $PSScriptRoot
$python = Join-Path $projectDir '.venv\Scripts\python.exe'
$launcher = Join-Path $projectDir 'launch.py'

if (-not (Test-Path -LiteralPath $python)) {
    Write-Error "The project Python environment is missing at '$python'. See README.md for setup."
    exit 1
}

$launchArgs = @($launcher)
if ($NoBrowser) {
    $launchArgs += '--no-browser'
}

& $python @launchArgs
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

if ($Load) {
    $url = 'http://127.0.0.1:8297'
    $status = Invoke-RestMethod -Uri "$url/api/status" -TimeoutSec 5
    if ($status.state -ne 'loaded') {
        Write-Host 'Loading Inkling 2 Mini model...'
        $loaded = Invoke-RestMethod -Uri "$url/api/model/load" -Method Post -TimeoutSec 600
        Write-Host "Model state: $($loaded.state)"
    }
}
