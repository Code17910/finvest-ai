$ErrorActionPreference = "Stop"
$projectRoot = (Get-Location).Path
$finvestExe = Join-Path $projectRoot ".venv\Scripts\finvest.exe"
if (-not (Test-Path $finvestExe)) {
    Write-Error 'finvest.exe not found. Did you run pip install -e ".[dev]" first?'
    exit 1
}
$action = New-ScheduledTaskAction -Execute $finvestExe -Argument "start" -WorkingDirectory $projectRoot
$trigger = New-ScheduledTaskTrigger -AtLogOn
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit (New-TimeSpan -Days 365)
$principal = New-ScheduledTaskPrincipal -UserId $env:USERNAME -LogonType Interactive
Register-ScheduledTask -TaskName "FINVEST-AI-Agent" -Action $action -Trigger $trigger -Settings $settings -Principal $principal -Force
Write-Host "Scheduled task 'FINVEST-AI-Agent' installed."
Write-Host "It will start automatically next time you log into Windows."
