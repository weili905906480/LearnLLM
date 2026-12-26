$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
if (Get-NetTCPConnection -LocalPort 4173 -State Listen -ErrorAction SilentlyContinue) {
    Start-Process 'http://localhost:4173/diy-llm/'
    return
}
Start-Process 'http://localhost:4173/diy-llm/'
& node './node_modules/vitepress/bin/vitepress.js' preview docs --host 127.0.0.1 --port 4173
