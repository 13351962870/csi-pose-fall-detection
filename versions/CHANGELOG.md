# 代码分版说明（v1 基线 / v2 改进）

## 1. 目录

```
versions/
├── v1_baseline/        # 中期汇报时的代码快照，一行未改，用于对比与留档
├── v2_improved/        # 改进版，改动见第 3 节
└── _bench/             # 对比脚本与原始结果（json）
    ├── bench_model.py      # 测试集指标 + 稳态延迟
    ├── bench_funcs.py      # 事件库坏文件、连续流默认参数、热力图尺寸
    ├── bench_cold.py       # 冷启动首个请求
    ├── threshold_scan.py   # 验证集阈值扫描
    ├── smoke_v2.py         # 12 个接口冒烟
    ├── v1.json / v2.json / funcs_v1.json / funcs_v2.json / threshold.json
```

v1 和 v2 都是完整可跑的副本，共用项目根的 `Data/` 与 `checkpoints/`，靠环境变量 `CSI_ROOT` 指回数据根。

## 2. 怎么跑

```powershell
$root = "D:\基于CSI的人体姿态与跌倒检测研究"
$py   = "$root\.venv\Scripts\python.exe"

# 跑 v1
$env:CSI_ROOT = $root; $env:PYTHONPATH = $root
& $py "$root\versions\_bench\bench_model.py" "$root\versions\_bench\v1.json"

# 跑 v2
$env:CSI_ROOT = $root; $env:PYTHONPATH = "$root\versions\v2_improved"
& $py "$root\versions\_bench\bench_model.py" "$root\versions\_bench\v2.json"

# 启动 v2 网页
$env:CSI_ROOT = $root; $env:PYTHONPATH = "$root\versions\v2_improved"
& $py "$root\versions\v2_improved\web\app.py"
```

## 3. 改动清单（共 5 个文件，+70 / −28 行）

| # | 问题 | 位置（v1） | 改法（v2） | 验证 |
|---|---|---|---|---|
| 1 | 归一化注释写“逐样本”，实现是整个划分共用一组极值 | `src/dataset.py` 10–11、30 | 注释与模块说明改成“每个划分的全局 min/max”，数学不动 | 指标逐位一致 |
| 2 | 网页端预处理是单样本 min/max，和训练口径不同，注释含糊 | `web/app.py` 97–98 | docstring 写明两条口径的差异与原因，不再让读者猜 | 代码审阅 |
| 3 | 热力图矩阵是 125 行（时间）× 90 列（子载波），前端横轴标 0–250 帧、纵轴标 0–90 子载波，轴与刻度反了 | `web/static/app.js` 335–354 | 横轴改标子载波 0–90，纵轴改标时间 0–250，轴标题对调 | 接口返回 (125,90) + 页面目视 |
| 4 | `MobileLiteCNN` 注释的特征图尺寸是旧参数的 | `src/models.py` 68–74 | 按实算改成 16×84×84 / 16×42×42 / 32×21×20 / 32×10×10 / 64×5×5 | 逐层打印形状，参数量 8,152 不变 |
| 5 | `events.json` 解析失败时静默返回空列表，下一次写事件把原文件覆盖掉 | `web/app.py` 186–199 | 新增 `_quarantine_events`：坏文件改名成 `events.json.corrupt-<时间戳>.json` 留档；写盘改 `tmp + os.replace` 原子写 | 两个坏文件用例均留档；v1 无留档 |
| 6 | 连续监测不传样本时默认塞一条跌倒样本，任何人点“运行”都必然报警 | `web/app.py` 492–494 | 改成返回 400 并提示“请先选择至少一段 CSI 片段” | v1 返回 200，v2 返回 400 |
| 7 | 未使用导入 | `src/dataset.py` 14 `import glob` | 删除 | 无引用 |
| 8 | 阈值 0.5 是散落的魔法数字，且没有实验依据 | `web/app.py` 486、`src/config.py` | 提到 `config.FALL_THRESHOLD`，并在注释里指向阈值扫描结果 | 扫描结果见第 5 节 |

附带的小改动：

- `src/config.py`：`ROOT_DIR` 支持 `CSI_ROOT` 环境变量，版本目录不用再拷一份 `Data` 和权重。
- `web/app.py`：`get_model` 加载后空跑 3 次做 warmup；`/api/predict` 增加 `request_ms`，把“纯前向”和“整个请求”拆成两个数。

## 4. 没有改的，以及为什么

1. **归一化的数学没有动。** 改成“只用训练集统计量、验证测试复用”在方法上更干净，但会让已训练的权重面对新的输入分布，必须重训两个模型，中期已定稿的 95.80% / 91.60% 会变。这一步留到下一阶段和跨域实验一起做。
2. **事件存储仍是 JSON + 进程内锁。** 原子写解决了“写一半”和“坏文件覆盖”两个问题，但多 worker 部署仍会互相覆盖；换 sqlite3 是下一步。
3. **热力图仍是原始 CSI 幅度图，不是模型注意力。** 换成 Grad-CAM 属于新增功能，不在这次“修 bug”的范围。
4. **连续流仍是样本拼接的模拟流。** 真实采集要接网卡，属于硬件依赖。
