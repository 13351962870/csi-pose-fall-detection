# v3_improved 改动与实测结论

## 怎么跑

```powershell
$env:CSI_ROOT="D:\基于CSI的人体姿态与跌倒检测研究"
cd versions\v3_improved
..\..\.venv\Scripts\python -m src.train --model mobilelite --epochs 40 --aug --save .\checkpoints
..\..\.venv\Scripts\python -m src.train --model lenet       --epochs 30 --aug --save .\checkpoints

# 网页（权重与 v2 隔离，不覆盖根目录 checkpoints）
$env:CSI_CKPT="D:\基于CSI的人体姿态与跌倒检测研究\versions\v3_improved\checkpoints"
..\..\.venv\Scripts\python web\app.py
```

## 四条改动

| # | 问题 | 落点 | 实测结论 |
|---|---|---|---|
| ① | MobileLite 用 GAP 抹平时间轴，sit/stand 混淆；损失无类别权重 | `src/models.py:78,88`（改为时间维 mean+std，128 维头）、`src/train.py:85`（加权 CE）、`src/dataset.py:121`（1/√f 权重） | **成立**：MobileLite 整体 91.60→94.20，sit 62.5→75.0，stand 71.0→90.3，跌倒召回 95.6 持平、误报 0.7%→0 |
| ② | 训练用理想居中切窗、推理滑窗位置随机，±50 帧掉 2~2.4 点 | `src/dataset.py:22,38,52`（随机平移/伸缩，`__getitem__` 里做）、`src/config.py:40`（±25、0.95–1.05） | **成立**：MobileLite 最差平移点 89.4→93.4（+4.0pt），原始精度同时 +2.6pt |
| ③ | 训练 `drop_last=True` 丢 9 条；小批次扰 BN | `src/dataset.py:114`、`src/train.py:89`（BN momentum 0.05） | 批次 62→63，3977 条全用；副作用已在 ① 的收益中体现 |
| ④ | 连续监测只有"连续 K 窗"投票，想加"跌倒后静止"门控 | `web/app.py:497`（`motion_energy`）、`:565`（`use_gate` 默认关）、`:588`（条件告警）；`src/config.py:46` | **不成立**：UT-HAR 七类能量比全在 0.98~1.01（`_bench/gate.json`），阈值 0.4 下 quiet 命中 0/11 窗，会把所有告警压掉。已改为可选开关，等实采连续流再启用 |

## 感知层

`src/csi_capture.py` 新增（UDP 收包 → 复数 CSI → 相位净化 → 250 帧窗口），`web/app.py:43,279` 接入 `/api/capture` 状态接口。
本机无 CSI 网卡，`live=false` 时自动回退样本模式，未做硬件验证。

## 最终数字（UT-HAR 测试集 500 条）

| 模型 | 版本 | 整体 | 跌倒召回 | 误报 | sit | stand | 参数 | 平移最差点 |
|---|---|---|---|---|---|---|---|---|
| LeNet | v2 | 95.80 | 95.6 | 0 | 92.5 | 87.1 | 295,655 | 93.4 |
| LeNet | v3 | 94.80 | **100.0** | 0.2 | 82.5 | **93.5** | 295,655 | **94.2** |
| MobileLite | v2 | 91.60 | 95.6 | 0.7 | 62.5 | 71.0 | 8,152 | 89.4 |
| MobileLite | v3 | **94.20** | 95.6 | **0** | **75.0** | **90.3** | 12,248 | **93.4** |

LeNet 上加权+增强是"换指标"：整体 −1.0、sit −10，换来跌倒召回 100% 与 stand +6.4，是否采用要看项目更看重哪一头。
