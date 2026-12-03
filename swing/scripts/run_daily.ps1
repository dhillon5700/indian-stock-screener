# Daily swing pipeline (Windows). Register once (18:30 IST shown for a PC set to IST):
#   schtasks /Create /TN "SwingDaily" /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 18:30 ^
#            /TR "powershell -ExecutionPolicy Bypass -File C:\path\to\Stock_Screener\swing\scripts\run_daily.ps1"
# The pipeline itself skips NSE holidays.
$Repo = Resolve-Path "$PSScriptRoot\..\.."
$Py = if ($env:SWING_PYTHON) { $env:SWING_PYTHON } else { "$env:USERPROFILE\anaconda3\envs\screener\python.exe" }
$LogDir = Join-Path $Repo "swing\storage\logs"
New-Item -ItemType Directory -Force -Path $LogDir | Out-Null
Set-Location $Repo
& $Py -m swing.main daily *>> (Join-Path $LogDir ("daily_" + (Get-Date -Format yyyyMMdd) + ".log"))
