Set fso = CreateObject("Scripting.FileSystemObject")
dir = fso.GetParentFolderName(WScript.ScriptFullName)
cmd = "powershell.exe -NoProfile -ExecutionPolicy Bypass -WindowStyle Hidden -File """ & dir & "\LLM-Engine-5090-Tray.ps1"" -OpenUI"
CreateObject("WScript.Shell").Run cmd, 0, False
