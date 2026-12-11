<#
.SYNOPSIS
    Launches Cognisense (demo.py) persistently using the project .venv.
#>
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$PythonExe   = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
$DemoScript  = Join-Path $ProjectRoot "demo.py"
$LogsDir     = Join-Path $ProjectRoot "logs"
$PidFile     = Join-Path $LogsDir "cognisense.pid"

if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
    Write-Error "Virtual environment Python not found at: $PythonExe"
    exit 1
}

if (-not (Test-Path -LiteralPath $DemoScript -PathType Leaf)) {
    Write-Error "Application entry point not found at: $DemoScript"
    exit 1
}

New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null

function Get-CognisenseProcesses {
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe' OR Name = 'pythonw.exe'" -ErrorAction SilentlyContinue |
        Where-Object {
            $_.ExecutablePath -and
            [string]::Equals($_.ExecutablePath, $PythonExe, [System.StringComparison]::OrdinalIgnoreCase) -and
            $_.CommandLine -and
            ($_.CommandLine -match '(^|[\s"\\/])demo\.py([\s"]|$)')
        }
}

$existing = @(Get-CognisenseProcesses)
if ($existing.Count -gt 0) {
    $pids = ($existing | ForEach-Object { $_.ProcessId }) -join ", "
    Write-Host "Cognisense is already running (PID: $pids). Skipping duplicate launch."
    exit 0
}

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$stdoutLog = Join-Path $LogsDir "cognisense_$timestamp.out.log"
$stderrLog = Join-Path $LogsDir "cognisense_$timestamp.err.log"

$proc = Start-Process `
    -FilePath $PythonExe `
    -ArgumentList @("-u", $DemoScript) `
    -WorkingDirectory $ProjectRoot `
    -WindowStyle Normal `
    -RedirectStandardOutput $stdoutLog `
    -RedirectStandardError $stderrLog `
    -PassThru

Set-Content -LiteralPath $PidFile -Value $proc.Id -Encoding ascii

Start-Sleep -Milliseconds 750
$proc.Refresh()
if ($proc.HasExited) {
    Write-Error "Cognisense exited prematurely (ExitCode: $($proc.ExitCode)). Check error log: $stderrLog"
    exit 1
}

Write-Host "Cognisense launched successfully."
Write-Host "  PID:        $($proc.Id)"
Write-Host "  Python:     $PythonExe"
Write-Host "  WorkDir:    $ProjectRoot"
Write-Host "  PID file:   $PidFile"
Write-Host "  Stdout log: $stdoutLog"
Write-Host "  Stderr log: $stderrLog"
exit 0
