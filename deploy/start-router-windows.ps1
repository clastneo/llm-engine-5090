param(
    [int]$Port = 8765,
    [int]$IdleUnload = 1800,
    [string]$Preload = "inkling-2-mini",
    [switch]$Stop
)

$ErrorActionPreference = "Stop"
$Distro = "Ubuntu-24.04"
$StateDir = Join-Path $env:LOCALAPPDATA "llm-engine-5090"
New-Item -ItemType Directory -Force -Path $StateDir | Out-Null
$PidFileWin = Join-Path $StateDir "router-$Port.wsl.pid"

# Stop existing Windows wsl.exe wrapper + WSL router process
if (Test-Path $PidFileWin) {
    $oldPid = (Get-Content $PidFileWin -ErrorAction SilentlyContinue).Trim()
    if ($oldPid -match '^\d+$') {
        Stop-Process -Id ([int]$oldPid) -Force -ErrorAction SilentlyContinue
    }
    Remove-Item $PidFileWin -Force -ErrorAction SilentlyContinue
}
wsl -d $Distro -- bash -lc "pkill -f 'llm-engine-5090.*router.*--port $Port' 2>/dev/null || true" | Out-Null

if ($Stop) {
    Write-Host "[llm-router-5090] Stopped router on port $Port."
    exit 0
}

$logPath = "/var/tmp/llm_router_5090_$Port.log"
$startup = New-CimInstance -ClassName Win32_ProcessStartup -Property @{ ShowWindow = [uint16]0 } -ClientOnly
$cmdLine = "wsl.exe -d $Distro -- /opt/llm-engine-5090/deploy/run-llm-router-5090.sh $Port $IdleUnload $Preload $logPath"
$res = Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = $cmdLine
    ProcessStartupInformation = $startup
}
if ($res.ReturnValue -ne 0) {
    Write-Error "[llm-router-5090] Win32_Process.Create failed with code $($res.ReturnValue)"
    exit 1
}
$winPid = [int]$res.ProcessId
Set-Content -Path $PidFileWin -Value $winPid
Write-Host "[llm-router-5090] Launched detached WSL2 router (WinPID=$winPid, Port=$Port, Preload=$Preload, Log=$logPath)"

$deadline = (Get-Date).AddSeconds(90)
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 1
    if (-not (Get-Process -Id $winPid -ErrorAction SilentlyContinue)) {
        Write-Error "[llm-router-5090] Router exited early. Check $logPath inside WSL $Distro"
        exit 1
    }
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:$Port/v1/router/status" -TimeoutSec 2
        if ($Preload -eq "none" -or $resp.active_model -eq $Preload) {
            Write-Host "[llm-router-5090] READY! active_model=$($resp.active_model) vram=$($resp.vram_used_mb)/$($resp.vram_total_mb) MiB UI=http://127.0.0.1:$Port/ui"
            exit 0
        }
    } catch {
        # Still starting/loading
    }
}

Write-Error "[llm-router-5090] Timed out waiting for router on port $Port"
exit 1
