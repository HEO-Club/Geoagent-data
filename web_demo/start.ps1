param([int]$Port = 4318)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Get-Command node -ErrorAction SilentlyContinue)) { throw '请先安装 Node.js 20 或更新版本。' }
if (-not $env:GEOAGENT_CODEX_BIN) {
    $geoCodex = Get-Command codex.exe -ErrorAction SilentlyContinue
    if ($geoCodex) { $env:GEOAGENT_CODEX_BIN = $geoCodex.Source }
}
$env:PORT = [string]$Port
Write-Host "GeoAgent Workbench: http://127.0.0.1:$Port"
node server.mjs
