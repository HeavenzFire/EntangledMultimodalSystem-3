# Legion 15 — additive local workspace bootstrap
# Owner: Zachary Dakota Hulse
# Preview by default. Creates only missing directories; never deletes or overwrites files.
[CmdletBinding()]
param(
    [switch]$Apply
)
$ErrorActionPreference = 'Stop'
$root = Join-Path $env:LOCALAPPDATA 'HeavenzFire\Sophia'
$dirs = @(
    $root,
    (Join-Path $root 'workspace'),
    (Join-Path $root 'state'),
    (Join-Path $root 'workers'),
    (Join-Path $root 'config'),
    (Join-Path $root 'display')
)
$missing = @($dirs | Where-Object { -not (Test-Path -LiteralPath $_) })
$existing = @($dirs | Where-Object { Test-Path -LiteralPath $_ })
Write-Output 'Legion 15 / Sophia local workspace'
Write-Output "Root: $root"
Write-Output "Existing paths: $($existing.Count)"
Write-Output "Directories to create: $($missing.Count)"
$missing | ForEach-Object { Write-Output "  + $_" }
if (-not $Apply) {
    Write-Output 'PREVIEW ONLY. Re-run with -Apply to create missing directories.'
    return
}
foreach ($dir in $missing) {
    New-Item -ItemType Directory -Path $dir -Force:$false | Out-Null
}
Write-Output 'Created missing directories only. Existing content was not changed.'
