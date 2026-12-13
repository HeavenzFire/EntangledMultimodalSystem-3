[CmdletBinding()]
param(
    [ValidateRange(1024, 65535)]
    [int]$Port = 18990
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

function Invoke-DockerJson {
    param([string[]]$DockerArgs)
    $raw = & docker @DockerArgs
    if ($LASTEXITCODE -ne 0) { throw "docker $($DockerArgs -join ' ') failed ($LASTEXITCODE)" }
    return ,($raw | ConvertFrom-Json)
}

$container = Invoke-DockerJson -DockerArgs @('inspect', 'heavenzfire-core')
if (-not $container -or $container.Count -lt 1) { throw 'Container inspect returned no container.' }
$c = $container[0]
if ($c.State.Status -ne 'running') { throw "Core container is not running: $($c.State.Status)" }

$networkNames = @($c.NetworkSettings.Networks.PSObject.Properties.Name)
if ($networkNames.Count -ne 1 -or $networkNames[0] -ne 'heavenzfire-local-isolated') {
    throw "Unexpected container networks: $($networkNames -join ', '). Exactly one isolated network is required."
}
$network = Invoke-DockerJson -DockerArgs @('network', 'inspect', 'heavenzfire-local-isolated')
if (-not $network[0].Internal) { throw 'Docker network is not marked Internal=true; egress-deny condition failed.' }

$binding = $c.NetworkSettings.Ports.'8080/tcp'
if (-not $binding -or $binding.Count -lt 1) { throw 'Expected container port 8080 is not published.' }
$actual = @($binding | ForEach-Object { "$($_.HostIp):$($_.HostPort)" })
$expected = "127.0.0.1:$Port"
if ($actual -notcontains $expected) { throw "Port bind mismatch. Expected $expected; observed $($actual -join ', ')." }
if ($actual.Count -ne 1) { throw "Unexpected additional published bindings: $($actual -join ', ')." }

$evidence = [ordered]@{
    verified_at_utc = [DateTime]::UtcNow.ToString('o')
    container = $c.Name.TrimStart('/')
    container_state = $c.State.Status
    image_id = $c.Image
    networks = $networkNames
    docker_network_internal = [bool]$network[0].Internal
    published_bindings = $actual
    result = 'PASS'
    scope = 'Docker network isolation and loopback port binding only; application telemetry is not measured.'
}
$evidence | ConvertTo-Json -Depth 6
