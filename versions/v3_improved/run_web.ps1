# 一键启动跌倒监测网页
# 用法：在项目根目录右键“使用 PowerShell 运行”，或执行 .\run_web.ps1
$base = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $base ".venv\Scripts\python.exe"

Write-Host "正在启动跌倒监测网页..." -ForegroundColor Cyan
Write-Host "启动后浏览器访问: http://127.0.0.1:5000" -ForegroundColor Green
& $py (Join-Path $base "web\app.py")
