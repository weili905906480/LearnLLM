$ErrorActionPreference = 'Stop'

# 注意：llama-cpp-python 装在全局 Python 3.14（C:\Python314），
# 不能用系统 PATH 里的 venv python（3.10，没有 llama-cpp-python）。
$Python = 'C:\Python314\python.exe'

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = (Resolve-Path (Join-Path $ScriptDir '..')).Path
$ServiceScript = Join-Path $ScriptDir 'minicpm5_2b_web_service.py'
$OutLog = Join-Path $RepoRoot 'minicpm5_2b_web_service.out.log'
$ErrLog = Join-Path $RepoRoot 'minicpm5_2b_web_service.err.log'
$Port = 8001

$connections = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
if ($connections) {
    $connections |
        Select-Object -ExpandProperty OwningProcess -Unique |
        ForEach-Object {
            Stop-Process -Id $_ -Force
        }
}

Start-Sleep -Seconds 1

foreach ($log in @($OutLog, $ErrLog)) {
    if (Test-Path $log) {
        Remove-Item $log -Force
    }
}

Start-Process -FilePath $Python -ArgumentList @(
    $ServiceScript,
    '--host', '127.0.0.1',
    '--port', "$Port"
) -WorkingDirectory $RepoRoot -RedirectStandardOutput $OutLog -RedirectStandardError $ErrLog -WindowStyle Hidden

Start-Sleep -Seconds 5

Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue |
    Select-Object LocalAddress, LocalPort, OwningProcess
