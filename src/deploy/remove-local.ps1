[CmdletBinding()]
param()

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$envFile = Join-Path (Join-Path $env:LOCALAPPDATA 'HeavenzFire\deploy') '.env'
$composeFile = Join-Path $scriptDir 'compose.yaml'

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { throw 'Docker CLI not found; nothing was changed.' }
if (Test-Path $envFile) {
    & docker compose --env-file $envFile -f $composeFile down --remove-orphans
    if ($LASTEXITCODE -ne 0) { throw "Compose teardown failed ($LASTEXITCODE)." }
} else {
    Write-Host 'No local deployment environment file found; no container teardown needed.'
}
Write-Host 'Container and compose network removed if present. Persistent data and cloud endpoint metadata were preserved.'
