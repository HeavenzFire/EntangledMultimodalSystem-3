# Sovereign Private Line launcher (Windows). No telemetry, no quota.
if (-not $env:SOVEREIGN_TOKEN) {
  $env:SOVEREIGN_TOKEN = Read-Host "Choose a long private-line token"
}
Write-Host "Checking local Ollama on 127.0.0.1:11434 ..."
try { Invoke-RestMethod http://127.0.0.1:11434/api/tags | Out-Null }
catch { Write-Host "Ollama not answering. Start Ollama, then: ollama pull qwen3:4b"; exit 1 }
python "$PSScriptRoot\server.py"
