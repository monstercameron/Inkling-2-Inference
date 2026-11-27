<#
.SYNOPSIS
Opens inbound Windows Defender Firewall rules on Private networks for Inkling Studio
LAN access (TCP 8297 for Classic Studio/API/MCP and TCP 8298 for GoWebComponents Web).
Run from an elevated (Administrator) PowerShell prompt if LAN devices cannot connect.
#>

$ErrorActionPreference = 'Stop'

$rules = @(
    @{ Name = 'Inkling Studio LAN (8297)'; Port = 8297 },
    @{ Name = 'Inkling Studio GWC Web LAN (8298)'; Port = 8298 }
)

foreach ($r in $rules) {
    $existing = Get-NetFirewallRule -DisplayName $r.Name -ErrorAction SilentlyContinue
    if ($existing) {
        Set-NetFirewallRule -DisplayName $r.Name -Enabled True -Profile Private,Domain -Action Allow | Out-Null
        Write-Host "Updated firewall rule: $($r.Name)"
    } else {
        New-NetFirewallRule -DisplayName $r.Name -Direction Inbound -Protocol TCP -LocalPort $r.Port -Profile Private,Domain -Action Allow | Out-Null
        Write-Host "Created firewall rule: $($r.Name)"
    }
}
Write-Host "LAN firewall rules ready for TCP 8297 and 8298."
