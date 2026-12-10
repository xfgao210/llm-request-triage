param(
    [string]$PythonExe = 'python',
    [string]$CloudflaredExe = 'cloudflared',
    [int]$Port = 4175
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path $PSScriptRoot -Parent
$runFolder = Join-Path $repoRoot ('tmp/pages-live-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $runFolder | Out-Null
$controller = $null
$tunnel = $null
$oldOrigin = $env:TRIAGE_DEMO_ORIGIN
$oldToken = $env:TRIAGE_DEMO_TOKEN
try {
    # The model server must already be running. Never expose its port.
    $model = Invoke-RestMethod 'http://127.0.0.1:8000/v1/models' -TimeoutSec 5
    if ('Qwen/Qwen2.5-0.5B-Instruct' -notin $model.data.id) { throw 'Start the Qwen model server first.' }
    $keyBytes = [byte[]]::new(32)
    [System.Security.Cryptography.RandomNumberGenerator]::Fill($keyBytes)
    $env:TRIAGE_DEMO_TOKEN = [Convert]::ToBase64String($keyBytes)
    $env:TRIAGE_DEMO_ORIGIN = 'https://hennyi-yin.github.io'
    $headers = @{Authorization = 'Bearer ' + $env:TRIAGE_DEMO_TOKEN}
    $controller = Start-Process -FilePath $PythonExe -ArgumentList "-u -X utf8 -m experiments.live_learned_demo --port $Port" -WorkingDirectory $repoRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput "$runFolder/controller.log" -RedirectStandardError "$runFolder/controller.stderr.log"
    $ready = $false
    for ($attempt = 0; $attempt -lt 30; $attempt++) {
        if ($controller.HasExited) { throw "Controller exited. See $runFolder" }
        try {
            $health = Invoke-RestMethod "http://127.0.0.1:$Port/api/health" -Headers $headers -TimeoutSec 2
            if ($health.backend.ready) { $ready = $true; break }
        } catch { Start-Sleep -Milliseconds 500 }
    }
    if (-not $ready) { throw "Controller did not become ready. See $runFolder" }
    $tunnel = Start-Process -FilePath $CloudflaredExe -ArgumentList "tunnel --url http://127.0.0.1:$Port --no-autoupdate --protocol http2" -WindowStyle Hidden -PassThru -RedirectStandardOutput "$runFolder/tunnel.log" -RedirectStandardError "$runFolder/tunnel.stderr.log"
    $endpoint = $null
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        if ($tunnel.HasExited) { throw "Tunnel exited. See $runFolder" }
        $log = Get-Content "$runFolder/tunnel.stderr.log" -Raw -ErrorAction SilentlyContinue
        if ($log -match 'https://[a-z0-9-]+\.trycloudflare\.com') { $endpoint = $Matches[0]; break }
        Start-Sleep -Milliseconds 500
    }
    if (-not $endpoint) { throw "No tunnel URL found. See $runFolder" }
    Write-Host 'Open https://hennyi-yin.github.io/llm-triage-dashboard/live.html'
    Write-Host "Controller URL: $endpoint"
    Write-Host "Demo access key: $env:TRIAGE_DEMO_TOKEN"
    Write-Host 'Paste both values into Connect a GPU backend. Keep this terminal open.'
    Read-Host 'Press Enter to close remote access' | Out-Null
} finally {
    # These process handles belong only to this script; terminate their children too.
    foreach ($ownedProcess in @($tunnel, $controller)) {
        if ($null -ne $ownedProcess -and -not $ownedProcess.HasExited) {
            $ownedProcess.Kill($true)
            $ownedProcess.WaitForExit()
        }
    }
    $env:TRIAGE_DEMO_ORIGIN = $oldOrigin
    $env:TRIAGE_DEMO_TOKEN = $oldToken
}
