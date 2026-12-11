<#
.SYNOPSIS
    Stops only the running Cognisense demo.py process launched from .venv.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe   = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$PidFile     = Join-Path $ProjectRoot "logs\cognisense.pid"

function Get-CognisenseProcesses {
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" -ErrorAction SilentlyContinue |
        Where-Object {
            $_.ExecutablePath -and
            [string]::Equals($_.ExecutablePath, $PythonExe, [System.StringComparison]::OrdinalIgnoreCase) -and
            $_.CommandLine -and
            ($_.CommandLine -match '(^|[\s"\\/])demo\.py([\s"]|$)')
        }
}

$running = @(Get-CognisenseProcesses)
if ($running.Count -eq 0) {
    if (Test-Path -LiteralPath $PidFile) {
        Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
    }
    Write-Host "No running Cognisense demo.py process found."
    exit 0
}

foreach ($procInfo in $running) {
    $targetPid = [int]$procInfo.ProcessId
    Write-Host "Stopping Cognisense process PID $targetPid ($($procInfo.CommandLine))..."
    Stop-Process -Id $targetPid -Force -ErrorAction Stop
}

Start-Sleep -Milliseconds 500
$remaining = @(Get-CognisenseProcesses)
if ($remaining.Count -gt 0) {
    $remPids = ($remaining | ForEach-Object { $_.ProcessId }) -join ", "
    Write-Error "Cognisense process(es) still running after stop attempt: $remPids"
    exit 1
}

if (Test-Path -LiteralPath $PidFile) {
    Remove-Item -LiteralPath $PidFile -Force -ErrorAction SilentlyContinue
}

Write-Host "Cognisense webcam process exited cleanly."
exit 0
