# Let the laptop (over Tailscale) reach this PC's dub server.
# Adds one inbound Windows Firewall rule: TCP <port> (default 8765, or DUBAPP_PORT) from Tailscale addresses only
# (100.64.0.0/10, fd7a:115c:a1e0::/48), for the Python that dubpipe\.venv runs on.
# Needs admin: asks for it (UAC) and runs itself again with the same port.
param([string]$Port = $(if ($env:DUBAPP_PORT) { $env:DUBAPP_PORT } else { '8765' }))
$ErrorActionPreference = 'Stop'
$name = "dubapp (Tailscale $Port)"

$admin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator)
if (-not $admin) {
    try {
        Start-Process powershell -Verb RunAs -Wait -ArgumentList @(
            '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', "`"$PSCommandPath`"", '-Port', $Port)
    } catch {
        Write-Host "FAILED: admin permission was not given ($($_.Exception.Message))."
        exit 1
    }
    $r = Get-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue
    if ($r) { Write-Host "OK: firewall rule '$name' is in place." } else { Write-Host "FAILED: rule was not created." }
    exit
}

# The venv python.exe is only a launcher; the process that listens is the base interpreter (pyvenv.cfg 'home').
$py = $null
$cfg = Join-Path $PSScriptRoot '..\..\dubpipe\.venv\pyvenv.cfg'
if (Test-Path $cfg) {
    $m = Select-String -Path $cfg -Pattern '^\s*home\s*=\s*(.+)$' | Select-Object -First 1
    if ($m) { $py = Join-Path $m.Matches[0].Groups[1].Value.Trim() 'python.exe' }
}

Get-NetFirewallRule -DisplayName $name -ErrorAction SilentlyContinue | Remove-NetFirewallRule
$rule = @{
    DisplayName   = $name
    Direction     = 'Inbound'
    Action        = 'Allow'
    Protocol      = 'TCP'
    LocalPort     = $Port
    RemoteAddress = @('100.64.0.0/10', 'fd7a:115c:a1e0::/48')
    Profile       = 'Any'
}
if ($py -and (Test-Path $py)) { $rule.Program = $py }
New-NetFirewallRule @rule | Out-Null
Write-Host "Created '$name' (program: $(if ($rule.Program) { $rule.Program } else { 'any' }))"
Start-Sleep -Seconds 2
