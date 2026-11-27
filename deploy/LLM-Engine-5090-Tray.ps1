param(
    [int]$Port = 8765,
    [int]$IdleUnload = 1800,
    [string]$Preload = "inkling-2-mini",
    [switch]$OpenUI
)

Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing

$BaseUrl = "http://127.0.0.1:$Port"
$UiUrl = "$BaseUrl/ui"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$StartScript = Join-Path $ScriptDir "start-router-windows.ps1"
$IconPath = Join-Path $ScriptDir "llm-engine-5090.ico"

# Single-instance check: if tray is already running, just open Control Center UI and exit!
$createdNew = $false
$mutex = New-Object System.Threading.Mutex($true, "Global\LLM_Engine_5090_Tray_$Port", [ref]$createdNew)
if (-not $createdNew) {
    Start-Process $UiUrl
    exit 0
}

function Test-RouterUp {
    try {
        $null = Invoke-RestMethod -Uri "$BaseUrl/health" -TimeoutSec 2
        return $true
    } catch {
        return $false
    }
}

function Start-RouterAsync([string]$preloadModel) {
    Start-Process -FilePath "powershell.exe" `
        -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-File", $StartScript, "-Port", "$Port", "-IdleUnload", "$IdleUnload", "-Preload", $preloadModel) `
        -WindowStyle Hidden | Out-Null
}

function Stop-RouterNow {
    Start-Process -FilePath "powershell.exe" `
        -ArgumentList @("-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-File", $StartScript, "-Port", "$Port", "-Stop") `
        -WindowStyle Hidden -Wait | Out-Null
}

function Invoke-RouterApiAsync([string]$path, [string]$jsonBody) {
    $url = "$BaseUrl$path"
    $cmd = "try { Invoke-RestMethod -Method Post -Uri '$url' -ContentType 'application/json' -Body '$jsonBody' -TimeoutSec 120 | Out-Null } catch {}"
    Start-Process -FilePath "powershell.exe" `
        -ArgumentList @("-NoProfile", "-WindowStyle", "Hidden", "-Command", $cmd) `
        -WindowStyle Hidden | Out-Null
}

$tray = New-Object System.Windows.Forms.NotifyIcon
if (Test-Path $IconPath) {
    $tray.Icon = New-Object System.Drawing.Icon($IconPath)
} else {
    $tray.Icon = [System.Drawing.SystemIcons]::Application
}
$tray.Text = "LLM Engine 5090 (:$Port) - Starting..."
$tray.Visible = $true

$menu = New-Object System.Windows.Forms.ContextMenuStrip

$miStatus = New-Object System.Windows.Forms.ToolStripMenuItem("Status: Checking...")
$miStatus.Enabled = $false

$miOpen = New-Object System.Windows.Forms.ToolStripMenuItem("Open Control Center UI (:$Port)")
$miOpen.Font = New-Object System.Drawing.Font($miOpen.Font, [System.Drawing.FontStyle]::Bold)
$miOpen.Add_Click({ Start-Process $UiUrl })

$miInk = New-Object System.Windows.Forms.ToolStripMenuItem("Preload Inkling-2-Mini (512K Max Speed)")
$miInk.Add_Click({
    $tray.ShowBalloonTip(2500, "LLM Engine 5090", "Loading Inkling-2-Mini (512K)...", [System.Windows.Forms.ToolTipIcon]::Info)
    Invoke-RouterApiAsync "/v1/router/preload" '{"model":"inkling-2-mini"}'
})

$miQ38 = New-Object System.Windows.Forms.ToolStripMenuItem("Preload Qwen3.8-27B (256K Max Speed)")
$miQ38.Add_Click({
    $tray.ShowBalloonTip(2500, "LLM Engine 5090", "Loading Qwen3.8-27B (256K)...", [System.Windows.Forms.ToolTipIcon]::Info)
    Invoke-RouterApiAsync "/v1/router/preload" '{"model":"qwen3.8-27b"}'
})

$miRaon = New-Object System.Windows.Forms.ToolStripMenuItem("Preload Raon-1-Mini (128K Hybrid MoE)")
$miRaon.Add_Click({
    $tray.ShowBalloonTip(2500, "LLM Engine 5090", "Loading Raon-1-Mini (128K)...", [System.Windows.Forms.ToolTipIcon]::Info)
    Invoke-RouterApiAsync "/v1/router/preload" '{"model":"raon-1-mini"}'
})

$miDual = New-Object System.Windows.Forms.ToolStripMenuItem("Dual Co-Resident Mode (Load Both, 0s Swap)")
$miDual.Add_Click({
    $tray.ShowBalloonTip(3000, "LLM Engine 5090", "Switching to Dual Co-Resident mode (both models in VRAM)...", [System.Windows.Forms.ToolTipIcon]::Info)
    Invoke-RouterApiAsync "/v1/router/preset" '{"preset":"dual_simultaneous","load_all":true}'
})

$miExcl = New-Object System.Windows.Forms.ToolStripMenuItem("Exclusive Max-Speed Mode (Hot-Swap)")
$miExcl.Add_Click({
    Invoke-RouterApiAsync "/v1/router/preset" '{"preset":"exclusive_max","load_all":false}'
    $tray.ShowBalloonTip(2500, "LLM Engine 5090", "Switched to Exclusive Max-Speed mode.", [System.Windows.Forms.ToolTipIcon]::Info)
})

$miUnload = New-Object System.Windows.Forms.ToolStripMenuItem("Unload VRAM (0 GB Standby)")
$miUnload.Add_Click({
    Invoke-RouterApiAsync "/v1/router/unload" '{}'
    $tray.ShowBalloonTip(2000, "LLM Engine 5090", "VRAM unloaded to standby.", [System.Windows.Forms.ToolTipIcon]::Info)
})

$miCopy = New-Object System.Windows.Forms.ToolStripMenuItem("Copy OpenAI / T3 Code API URL")
$miCopy.Add_Click({
    [System.Windows.Forms.Clipboard]::SetText("$BaseUrl/v1")
    $tray.ShowBalloonTip(2000, "LLM Engine 5090", "Copied $BaseUrl/v1 to clipboard.", [System.Windows.Forms.ToolTipIcon]::Info)
})

$miRestart = New-Object System.Windows.Forms.ToolStripMenuItem("Start / Restart Router (:$Port)")
$miRestart.Add_Click({
    $tray.ShowBalloonTip(2500, "LLM Engine 5090", "Starting router on :$Port...", [System.Windows.Forms.ToolTipIcon]::Info)
    Start-RouterAsync $Preload
})

$miStop = New-Object System.Windows.Forms.ToolStripMenuItem("Stop Router")
$miStop.Add_Click({
    Stop-RouterNow
    $tray.ShowBalloonTip(2000, "LLM Engine 5090", "Router stopped.", [System.Windows.Forms.ToolTipIcon]::Info)
})

$miLog = New-Object System.Windows.Forms.ToolStripMenuItem("View Router Log")
$miLog.Add_Click({
    Start-Process -FilePath "powershell.exe" -ArgumentList @("-NoExit", "-Command", "wsl -d Ubuntu-24.04 -- tail -n 80 -f /var/tmp/llm_router_5090_$Port.log")
})

$miExitKeep = New-Object System.Windows.Forms.ToolStripMenuItem("Exit Tray (Keep Router Running)")
$miExitKeep.Add_Click({
    $tray.Visible = $false
    [System.Windows.Forms.Application]::Exit()
})

$miExitStop = New-Object System.Windows.Forms.ToolStripMenuItem("Stop Router && Exit")
$miExitStop.Add_Click({
    Stop-RouterNow
    $tray.Visible = $false
    [System.Windows.Forms.Application]::Exit()
})

[void]$menu.Items.Add($miStatus)
[void]$menu.Items.Add((New-Object System.Windows.Forms.ToolStripSeparator))
[void]$menu.Items.Add($miOpen)
[void]$menu.Items.Add($miCopy)
[void]$menu.Items.Add((New-Object System.Windows.Forms.ToolStripSeparator))
[void]$menu.Items.Add($miInk)
[void]$menu.Items.Add($miQ38)
[void]$menu.Items.Add($miRaon)
[void]$menu.Items.Add($miDual)
[void]$menu.Items.Add($miExcl)
[void]$menu.Items.Add($miUnload)
[void]$menu.Items.Add((New-Object System.Windows.Forms.ToolStripSeparator))
[void]$menu.Items.Add($miRestart)
[void]$menu.Items.Add($miStop)
[void]$menu.Items.Add($miLog)
[void]$menu.Items.Add((New-Object System.Windows.Forms.ToolStripSeparator))
[void]$menu.Items.Add($miExitKeep)
[void]$menu.Items.Add($miExitStop)

$tray.ContextMenuStrip = $menu
$tray.Add_DoubleClick({ Start-Process $UiUrl })

# Auto-start router if not already listening
if (-not (Test-RouterUp)) {
    $tray.ShowBalloonTip(3000, "LLM Engine 5090", "Starting RTX 5090 router on :$Port ($Preload)...", [System.Windows.Forms.ToolTipIcon]::Info)
    Start-RouterAsync $Preload
} elseif ($OpenUI) {
    Start-Process $UiUrl
}

# Periodic 3s non-blocking status poll
$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 3000
$script:openedOnce = $false
$timer.Add_Tick({
    try {
        $st = Invoke-RestMethod -Uri "$BaseUrl/v1/router/status" -TimeoutSec 1
        $usedG = [math]::Round(($st.vram_used_mb / 1024.0), 1)
        $totG = [math]::Round(($st.vram_total_mb / 1024.0), 1)
        $act = if ($st.co_resident -and $st.loaded_count -ge 2) { "Dual Co-Res" } elseif ($st.active_model) { $st.active_model } else { "Standby (0 GB)" }
        $miStatus.Text = "LIVE · $act · ${usedG}/${totG} GiB"
        $tip = "LLM Engine 5090 (:$Port) - $act (${usedG}/${totG}G)"
        if ($tip.Length -gt 63) { $tip = $tip.Substring(0, 63) }
        $tray.Text = $tip
        if ($OpenUI -and -not $script:openedOnce) {
            $script:openedOnce = $true
            Start-Process $UiUrl
        }
    } catch {
        $miStatus.Text = "OFFLINE (click Start / Restart)"
        $tray.Text = "LLM Engine 5090 (:$Port) - Offline"
    }
})
$timer.Start()

try {
    [System.Windows.Forms.Application]::Run()
} finally {
    $timer.Stop()
    $tray.Dispose()
    $mutex.ReleaseMutex() | Out-Null
    $mutex.Dispose()
}
