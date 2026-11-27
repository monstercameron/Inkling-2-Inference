param([switch]$NoBrowser)

$ErrorActionPreference = 'Stop'
$projectDir = $PSScriptRoot
$url = 'http://127.0.0.1:8297'
try {
    $python = Join-Path $projectDir '.venv\Scripts\python.exe'
    Push-Location -LiteralPath $projectDir
    try {
        $manager = & $python -m inkling_server.maintenance status | ConvertFrom-Json
        if ($LASTEXITCODE -ne 0) { throw 'Could not inspect the maintenance database.' }
        if ($manager.managed) {
            & $python -m inkling_server.maintenance recover --wait
            if ($LASTEXITCODE -ne 0) { throw 'Backend recovery failed. Inspect the recovery ID and diagnostics.' }
            if (-not $NoBrowser) { Start-Process $url }
            return
        }
    } finally {
        Pop-Location
    }
    # On some Windows ARM installations the listener's State is missing from
    # Get-NetTCPConnection, but its owning PID and zero remote port are present.
    $listeners = @(Get-NetTCPConnection -LocalAddress '127.0.0.1' -LocalPort 8297 -ErrorAction SilentlyContinue |
        Where-Object { $_.RemotePort -eq 0 -and $_.OwningProcess -gt 0 })
    if ($listeners.Count) {
        if ($listeners.Count -ne 1) { throw 'More than one server is bound to port 8297.' }
        $serverPid = [int]$listeners[0].OwningProcess
        $process = Get-CimInstance Win32_Process -Filter "ProcessId = $serverPid"
        if (-not $process -or $process.CommandLine -notmatch 'uvicorn\s+inkling_server\.app:app') {
            throw 'Port 8297 belongs to a different program. It was left running.'
        }
        Write-Host 'Unloading the Inkling model; this can take some time...'
        $result = Invoke-RestMethod -Uri "$url/api/model/unload" -Method Post -TimeoutSec 600
        if ($result.state -ne 'unloaded') { throw 'The model did not unload; the server was left running.' }
        Stop-Process -Id $serverPid
        # Process termination can be asynchronous even when Wait-Process returns.
        $deadline = [DateTime]::UtcNow.AddSeconds(30)
        do {
            Start-Sleep -Milliseconds 250
            $remaining = Get-CimInstance Win32_Process -Filter "ProcessId = $serverPid"
        } while ($remaining -and $remaining.CreationDate -eq $process.CreationDate -and [DateTime]::UtcNow -lt $deadline)
        if ($remaining -and $remaining.CreationDate -eq $process.CreationDate) { throw 'The server did not stop.' }
    } else {
        $existing = $null
        try { $existing = Invoke-RestMethod -Uri "$url/api/status" -TimeoutSec 2 } catch { }
        if ($existing) { throw 'A server is responding on port 8297, but its process could not be identified. It was left running.' }
    }
    Write-Host 'Starting Inkling Studio. The model will remain unloaded until you select Load model.'
    if ($NoBrowser) {
        & (Join-Path $projectDir '.venv\Scripts\python.exe') (Join-Path $projectDir 'launch.py') --no-browser
    } else {
        & (Join-Path $projectDir '.venv\Scripts\python.exe') (Join-Path $projectDir 'launch.py')
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} catch {
    Write-Error $_
    exit 1
}
