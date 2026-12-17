# 一键启动 v4 网页（双通道 + 房间预警 + 安全演练 + 设备接入）
# 用法：在本目录右键“使用 PowerShell 运行”，或执行 .\run_web.ps1
$base = Split-Path -Parent $MyInvocation.MyCommand.Path
$root = Split-Path -Parent (Split-Path -Parent $base)   # 项目根 D:\基于CSI...
$py = Join-Path $root ".venv\Scripts\python.exe"

$env:PYTHONPATH = $base
$env:CSI_ROOT = $base
$env:CSI_DATA = Join-Path $root "Data"
$env:CSI_CKPT = Join-Path $base "checkpoints_1ch"       # 单模型：幅度流
$env:CSI_CKPT_1CH = Join-Path $base "checkpoints_1ch"   # 融合成员里的幅度流
$env:CSI_CKPT_DUAL = Join-Path $base "checkpoints"       # 双通道（融合成员）

# 设备接收端（模拟护士站 / 家属手机），单独一个进程，被占用就跳过
$recv = Get-NetTCPConnection -LocalPort 5055 -State Listen -ErrorAction SilentlyContinue
if (-not $recv) {
  Start-Process -FilePath $py -ArgumentList "tools\mock_device_receiver.py", "--port", "5055" `
    -WorkingDirectory $base -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $base "_dev_out.log") `
    -RedirectStandardError (Join-Path $base "_dev_err.log")
  Write-Host "设备接收端已启动：127.0.0.1:5055（日志 _dev_out.log）" -ForegroundColor DarkGray
}

Write-Host "v4 网页启动中，浏览器访问 http://127.0.0.1:5000" -ForegroundColor Cyan
& $py -m web.app
