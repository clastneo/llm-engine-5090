param(
    [switch]$InstallNow,
    [switch]$AutoStart,
    [switch]$Launch
)

$ErrorActionPreference = "Stop"

$WinDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$DeployDir = Split-Path -Parent $WinDir
$DistDir = Join-Path $DeployDir "dist"
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null

$Csc = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"
if (-not (Test-Path $Csc)) {
    throw "csc.exe not found at $Csc"
}

$IconPath = Join-Path $DeployDir "llm-engine-5090.ico"
$AppSrc = Join-Path $WinDir "LLMEngine5090.cs"
$SetupSrc = Join-Path $WinDir "SetupInstaller.cs"
$AppExe = Join-Path $DistDir "LLMEngine5090.exe"
$SetupExe = Join-Path $DistDir "LLMEngine5090-Setup.exe"

Write-Host "[build] Compiling LLMEngine5090.exe..."
& $Csc /nologo /target:winexe /platform:x64 /optimize+ `
    "/win32icon:$IconPath" `
    /r:System.Windows.Forms.dll `
    /r:System.Drawing.dll `
    /r:System.Management.dll `
    "/out:$AppExe" `
    $AppSrc
if ($LASTEXITCODE -ne 0) { throw "Failed to build LLMEngine5090.exe" }

Write-Host "[build] Compiling self-contained LLMEngine5090-Setup.exe..."
& $Csc /nologo /target:winexe /platform:x64 /optimize+ `
    "/win32icon:$IconPath" `
    /r:System.Windows.Forms.dll `
    /r:System.Drawing.dll `
    "/resource:$AppExe,LLMEngine5090.exe" `
    "/resource:$IconPath,llm-engine-5090.ico" `
    "/out:$SetupExe" `
    $SetupSrc
if ($LASTEXITCODE -ne 0) { throw "Failed to build LLMEngine5090-Setup.exe" }

$appInfo = Get-Item $AppExe
$setupInfo = Get-Item $SetupExe
Write-Host ("[build] OK: {0} ({1:N0} bytes)" -f $appInfo.FullName, $appInfo.Length)
Write-Host ("[build] OK: {0} ({1:N0} bytes)" -f $setupInfo.FullName, $setupInfo.Length)

if ($InstallNow) {
    $iArgs = @("--install", "--quiet")
    if ($AutoStart) { $iArgs += "--autostart" }
    if ($Launch) { $iArgs += "--launch" }
    Write-Host ("[install] Running {0} {1}" -f $SetupExe, ($iArgs -join " "))
    $p = Start-Process -FilePath $SetupExe -ArgumentList $iArgs -Wait -PassThru
    if ($p.ExitCode -ne 0) { throw "Installer exited with code $($p.ExitCode)" }
    Write-Host "[install] Installed to $env:LOCALAPPDATA\Programs\LLM-Engine-5090"
}
