$ErrorActionPreference = "Stop"
$DeployDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$VbsPath = Join-Path $DeployDir "LLM-Engine-5090-Launcher.vbs"
$IconPath = Join-Path $DeployDir "llm-engine-5090.ico"

$wsh = New-Object -ComObject WScript.Shell
$targets = @(
    (Join-Path ([Environment]::GetFolderPath("Desktop")) "LLM Engine 5090.lnk"),
    (Join-Path ([Environment]::GetFolderPath("Programs")) "LLM Engine 5090.lnk")
)

foreach ($lnkPath in $targets) {
    $sc = $wsh.CreateShortcut($lnkPath)
    $sc.TargetPath = "wscript.exe"
    $sc.Arguments = "`"$VbsPath`""
    $sc.WorkingDirectory = $DeployDir
    $sc.IconLocation = "$IconPath,0"
    $sc.Description = "LLM Engine 5090 · RTX 5090 Local Router & Control Center (:8765)"
    $sc.Save()
    Write-Host "[shortcut] Created: $lnkPath"
}
