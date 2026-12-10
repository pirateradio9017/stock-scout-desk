# 可选：将每日定时推票注册到 Windows 计划任务（即使未打开网页服务，也会在后台准时生成快照）
# 如需启用，在 PowerShell 中执行本脚本即可。
$ErrorActionPreference = "Stop"

$PyExe = "C:\Users\STRIX\.gemini\antigravity\scratch\quant-research-desk\.venv\Scripts\python.exe"
$Runner = "C:\Users\STRIX\.gemini\antigravity\scratch\stock-scout-desk\scripts\run_scheduled_picks.py"

$Jobs = @(
  @{ Name = "StockScout_CN_1450"; Market = "CN"; Time = "14:50"; Desc = "A股工作日14:50尾盘量化推票" },
  @{ Name = "StockScout_US_2200"; Market = "US"; Time = "22:00"; Desc = "美股工作日22:00盘前挂单预案推票" },
  @{ Name = "StockScout_US_2315"; Market = "US"; Time = "23:15"; Desc = "美股工作日23:15开盘45分钟量价确认推票" }
)

foreach ($j in $Jobs) {
  $action = New-ScheduledTaskAction -Execute $PyExe -Argument "`"$Runner`" --market $($j.Market) --trigger win_task_$($j.Time.Replace(':',''))"
  $trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Monday,Tuesday,Wednesday,Thursday,Friday -At $j.Time
  # 不启用 -StartWhenAvailable，避免周五关机导致周六早开机补跑周五定时任务；且 run_scheduled_picks.py 内置双休与法定节假日守卫
  $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
  Register-ScheduledTask -TaskName $j.Name -Action $action -Trigger $trigger -Settings $settings -Description $j.Desc -Force | Out-Null
  Write-Host "已注册计划任务: $($j.Name) -> 工作日 $($j.Time) ($($j.Desc))"
}
Write-Host "全部每日推票计划任务注册完成。"
