[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string]$Image,

    [ValidateRange(1024, 65535)]
    [int]$Port = 18990,

    [string]$DataDirectory = (Join-Path $env:LOCALAPPDATA 'HeavenzFire\data')
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$composeFile = Join-Path $scriptDir 'compose.yaml'
$stateDir = Join-Path $env:LOCALAPPDATA 'HeavenzFire\deploy'
$envFile = Join-Path $stateDir '.env'

function Invoke-Docker {
    param([string[]]$DockerArgs)
    & docker @DockerArgs
    if ($LASTEXITCODE -ne 0) { throw "docker $($DockerArgs -join ' ') failed with exit code $LASTEXITCODE" }
}

if (-not $IsWindows) { throw 'This operator script is Windows-first. Use an independently reviewed Linux deployment plan on Linux.' }
# Compose .env is parsed before containers start. Reject control/interpolation syntax
# rather than allowing caller input to add variables or alter Compose configuration.
$imagePattern = '^(?:[A-Za-z0-9.-]+(?::[0-9]{1,5})?/)?(?:[A-Za-z0-9._-]+/)*[A-Za-z0-9][A-Za-z0-9._-]*(?::[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}|@sha256:[a-f0-9]{64})?
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { throw 'Docker CLI not found. Install/start Docker Desktop manually; no installer is run by this script.' }
Invoke-Docker -DockerArgs @('info', '--format', '{{.ServerVersion}}') | Out-Null
if (-not (Test-Path $composeFile)) { throw "Missing compose file: $composeFile" }
if ([string]::IsNullOrWhiteSpace($DataDirectory)) { throw 'DataDirectory cannot be empty.' }

$resolvedData = [System.IO.Path]::GetFullPath($DataDirectory)
New-Item -ItemType Directory -Force -Path $stateDir, $resolvedData | Out-Null
# Restrict local state to the current Windows account; Docker bind-mount ACL behavior
# still depends on Docker Desktop/WSL configuration and must be verified by the operator.
try {
    $acl = Get-Acl $stateDir
    $acl.SetAccessRuleProtection($true, $false)
    $identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
    $rule = New-Object System.Security.AccessControl.FileSystemAccessRule(
        $identity, 'FullControl', 'ContainerInherit,ObjectInherit', 'None', 'Allow'
    )
    $acl.SetAccessRule($rule)
    Set-Acl -Path $stateDir -AclObject $acl
} catch {
    throw "Could not harden deployment-state ACL; refusing deployment: $($_.Exception.Message)"
}

$envLines = @(
    "HF_CORE_IMAGE=$Image"
    "HF_CORE_PORT=$Port"
    "HF_DATA_DIRECTORY=$($resolvedData -replace '\\','/')"
    'HF_CONTAINER_UID=10001'
    'HF_CONTAINER_GID=10001'
)
[System.IO.File]::WriteAllLines($envFile, $envLines, [System.Text.UTF8Encoding]::new($false))

try {
    Invoke-Docker -DockerArgs @('compose', '--env-file', $envFile, '-f', $composeFile, 'config', '--quiet')
    Invoke-Docker -DockerArgs @('compose', '--env-file', $envFile, '-f', $composeFile, 'up', '-d', '--pull', 'never')
    & (Join-Path $scriptDir 'verify.ps1') -Port $Port
    if ($LASTEXITCODE -ne 0) { throw 'Independent verification failed.' }
    Write-Host "Local core started. Loopback endpoint: http://127.0.0.1:$Port"
    Write-Host "Local data: $resolvedData"
} catch {
    Write-Error $_
    throw
}

if ($Image -notmatch $imagePattern) { throw 'Image must be a conservative Docker image reference (repository plus optional tag or sha256 digest); whitespace and Compose metacharacters are rejected.' }
if ($DataDirectory -match '[\r\n$#=]' -or $DataDirectory -match '["'']') {
    throw 'DataDirectory contains characters unsafe for the generated Compose environment file.'
}

if (-not (Get-Command docker -ErrorAction SilentlyContinue)) { throw 'Docker CLI not found. Install/start Docker Desktop manually; no installer is run by this script.' }
Invoke-Docker -DockerArgs @('info', '--format', '{{.ServerVersion}}') | Out-Null
if (-not (Test-Path $composeFile)) { throw "Missing compose file: $composeFile" }
if ([string]::IsNullOrWhiteSpace($DataDirectory)) { throw 'DataDirectory cannot be empty.' }

$resolvedData = [System.IO.Path]::GetFullPath($DataDirectory)
New-Item -ItemType Directory -Force -Path $stateDir, $resolvedData | Out-Null
# Restrict local state to the current Windows account; Docker bind-mount ACL behavior
# still depends on Docker Desktop/WSL configuration and must be verified by the operator.
try {
    $acl = Get-Acl $stateDir
    $acl.SetAccessRuleProtection($true, $false)
    $identity = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
    $rule = New-Object System.Security.AccessControl.FileSystemAccessRule(
        $identity, 'FullControl', 'ContainerInherit,ObjectInherit', 'None', 'Allow'
    )
    $acl.SetAccessRule($rule)
    Set-Acl -Path $stateDir -AclObject $acl
} catch {
    Write-Warning "Could not harden deployment-state ACL automatically: $($_.Exception.Message)"
}

$envLines = @(
    "HF_CORE_IMAGE=$Image"
    "HF_CORE_PORT=$Port"
    "HF_DATA_DIRECTORY=$($resolvedData -replace '\\','/')"
    'HF_CONTAINER_UID=10001'
    'HF_CONTAINER_GID=10001'
)
[System.IO.File]::WriteAllLines($envFile, $envLines, [System.Text.UTF8Encoding]::new($false))

try {
    Invoke-Docker -DockerArgs @('compose', '--env-file', $envFile, '-f', $composeFile, 'config', '--quiet')
    Invoke-Docker -DockerArgs @('compose', '--env-file', $envFile, '-f', $composeFile, 'up', '-d', '--pull', 'never')
    & (Join-Path $scriptDir 'verify.ps1') -Port $Port
    if ($LASTEXITCODE -ne 0) { throw 'Independent verification failed.' }
    Write-Host "Local core started. Loopback endpoint: http://127.0.0.1:$Port"
    Write-Host "Local data: $resolvedData"
} catch {
    Write-Error $_
    throw
}
