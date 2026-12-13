[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [uri]$Endpoint,

    [Parameter(Mandatory = $true)]
    [ValidateNotNullOrEmpty()]
    [string[]]$AllowedHost,

    [string]$StateDirectory = (Join-Path $env:LOCALAPPDATA 'HeavenzFire\deploy')
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

if ($Endpoint.Scheme -ne 'https') { throw 'Cloud endpoint must use HTTPS.' }
if ($Endpoint.Port -ne 443) { throw 'Cloud endpoint must use the standard HTTPS port 443.' }
if (-not [string]::IsNullOrEmpty($Endpoint.UserInfo)) { throw 'Endpoint must not embed credentials.' }
if (-not [string]::IsNullOrEmpty($Endpoint.Query) -or -not [string]::IsNullOrEmpty($Endpoint.Fragment)) {
    throw 'Endpoint must not include query parameters or fragments.'
}
$normalizedAllowed = @($AllowedHost | ForEach-Object { $_.Trim().ToLowerInvariant() })
if ($normalizedAllowed -notcontains $Endpoint.DnsSafeHost.ToLowerInvariant()) {
    throw "Endpoint host '$($Endpoint.DnsSafeHost)' is not in the explicit allowlist."
}
$parsedIp = $null
if ([System.Net.IPAddress]::TryParse($Endpoint.DnsSafeHost, [ref]$parsedIp)) {
    throw 'Use a DNS hostname in the allowlist, not a raw IP address.'
}

New-Item -ItemType Directory -Force -Path $StateDirectory | Out-Null
$target = Join-Path $StateDirectory 'cloud-endpoint.json'
$record = [ordered]@{
    endpoint = $Endpoint.GetLeftPart([System.UriPartial]::Path).TrimEnd('/')
    allowed_host = $Endpoint.DnsSafeHost.ToLowerInvariant()
    transport = 'HTTPS'
    enabled = $false
    credentials = 'not-stored; supply separately at runtime'
    egress_policy = 'deny-by-default; explicit DNS and TCP/443 allowlist required at gateway'
    created_at_utc = [DateTime]::UtcNow.ToString('o')
}
$record | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $target -Encoding utf8
Write-Host "Validated optional endpoint metadata: $target"
Write-Host 'No cloud connection or deployment was made. Cloud remains DISABLED until a separately reviewed gateway enforces the allowlist.'
