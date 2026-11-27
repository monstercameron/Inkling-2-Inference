<#
.SYNOPSIS
Creates Start Menu and Desktop shortcuts for the native Windows Inkling Studio
GoWebComponents Desktop + System Tray application (`bin\InklingStudio.exe`).
#>

$ErrorActionPreference = 'Stop'
$projectDir = $PSScriptRoot
$desktopExe = Join-Path $projectDir 'bin\InklingStudio.exe'
$iconPath = Join-Path $projectDir 'assets\inkling-studio.ico'

if (-not (Test-Path -LiteralPath $desktopExe)) {
    Write-Host "Building native InklingStudio.exe first..."
    & go run ./tools/build -target all
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if (-not (Test-Path -LiteralPath $iconPath)) {
    Write-Error "Missing icon at '$iconPath'."
    exit 1
}

$startMenuDir = Join-Path $env:APPDATA 'Microsoft\Windows\Start Menu\Programs'
$desktopDir = [Environment]::GetFolderPath('Desktop')
$targets = @(
    (Join-Path $startMenuDir 'Inkling Studio.lnk'),
    (Join-Path $desktopDir 'Inkling Studio.lnk')
)

$wsh = New-Object -ComObject WScript.Shell
foreach ($lnkPath in $targets) {
    $shortcut = $wsh.CreateShortcut($lnkPath)
    $shortcut.TargetPath = $desktopExe
    $shortcut.Arguments = ''
    $shortcut.WorkingDirectory = $projectDir
    $shortcut.IconLocation = "$iconPath,0"
    $shortcut.Description = 'Inkling Studio — Native Desktop + System Tray (GoWebComponents v8)'
    $shortcut.Save()
    Write-Host "Created shortcut: $lnkPath -> $desktopExe"
}

$shell = New-Object -ComObject Shell.Application
$folder = $shell.Namespace($startMenuDir)
$item = $folder.ParseName('Inkling Studio.lnk')
$pinned = $false
if ($null -ne $item) {
    foreach ($verb in $item.Verbs()) {
        $name = ($verb.Name -replace '&', '').Trim()
        if ($name -match '^Pin to taskbar$') {
            $verb.DoIt()
            $pinned = $true
            Write-Host 'Invoked Shell verb: Pin to taskbar'
            break
        }
    }
}

$taskbarLnk = Join-Path $env:APPDATA 'Microsoft\Internet Explorer\Quick Launch\User Pinned\TaskBar\Inkling Studio.lnk'
Start-Sleep -Milliseconds 600
if (Test-Path -LiteralPath $taskbarLnk) {
    Write-Host "Taskbar pin confirmed: $taskbarLnk"
} elseif ($pinned) {
    Write-Host 'Pin verb invoked; Windows may take a moment to refresh the taskbar.'
} else {
    Write-Host 'Windows 11 restricts programmatic taskbar pinning for scripts.'
    Write-Host "Right-click 'Inkling Studio' on your Desktop or Start Menu and choose 'Pin to taskbar' (or drag it onto the taskbar)."
}
