# 基于 CSI 的人体姿态与跌倒检测（初版）

利用 WiFi 信道状态信息（CSI）的子载波幅度/相位时序变化，用轻量级深度学习模型
完成人体动作分类与跌倒检测；重点关注模型在**跨人员、跨房间**场景下的泛化能力。

## 1. 课题做什么

- 非接触式感知：不依赖摄像头、不需要穿戴设备，通过 WiFi 信号扰动识别动作。
- 动作类别（UT-HAR，共 7 类）：lie down（躺下）、**fall（跌倒）**、walk（走路）、
  pickup（捡起）、run（跑步）、sit down（坐下）、stand up（站起）。
- 输入：CSI 时序图，形状 `1 × 250（时间片）× 90（子载波）`。
- 模型：轻量 CNN（LeNet 风格 / 深度可分离 MobileLite），初版先跑通监督分类基线。

## 2. 目录结构

```
基于CSI的人体姿态与跌倒检测研究/
├── benchmark_src/                 # SenseFi 官方参考源码（只读对照）
├── Data/
│   └── UT_HAR/
│       ├── data/  X_train/X_val/X_test.csv   # npy 二进制，形状 (N,250,90)
│       └── label/ y_train/y_val/y_test.csv   # npy 二进制，形状 (N,)
├── src/
│   ├── config.py                   # 路径、类别名、超参数
│   ├── dataset.py                  # 数据加载与归一化
│   ├── models.py                  # 轻量 CNN / MobileLite 模型
│   ├── metrics.py                 # 精度、每类指标、混淆矩阵、跌倒专项指标
│   ├── train.py                    # 训练 / 验证 / 测试入口
│   └── predict.py                  # 推理与跌倒告警
├── web/                            # 跌倒监测网页（Flask）
│   ├── app.py                      # 后端：模型加载、推理接口
│   ├── export_samples.py          # 从测试集导出演示样本
│   ├── samples/                    # 14 条演示 CSI 样本 + 清单
│   ├── templates/index.html         # 页面结构
│   └── static/                     # 样式与前端交互脚本
├── checkpoints/                    # 训练保存的最优权重
├── run_web.ps1                     # 一键启动网页
├── requirements.txt
└── README.md
```

## 3. 环境准备

- Python 3.10（项目内已建虚拟环境 `.venv`）
- 安装依赖（CPU 版 PyTorch 即可）：

```powershell
# 在项目根目录
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 4. 运行

```powershell
# 训练 LeNet 风格 CNN（默认 30 轮）
.\.venv\Scripts\python.exe -m src.train --model lenet --epochs 30

# 训练深度可分离轻量 CNN
.\.venv\Scripts\python.exe -m src.train --model mobilelite --epochs 30

# 加载权重推理，输出动作类别与跌倒告警
.\.venv\Scripts\python.exe -m src.predict --model lenet
```

## 5. 网页演示（跌倒监测界面）

面向老年人防跌倒场景的 Web 页面：上传 CSI 样本或载入演示样本即可判定动作，
跌倒时弹出红色告警与处置流程；当前不接摄像头，使用已有数据集样本。

启动方式（二选一）：

```powershell
# 方式一：双击或运行一键脚本
.\run_web.ps1

# 方式二：命令行启动
.\.venv\Scripts\python.exe web\app.py
```

启动后浏览器访问 http://127.0.0.1:5000 。

页面功能：

- 模型切换：LeNetCNN（精度优先）/ MobileLiteCNN（轻量化）；
- 输入：选择 14 条演示样本，或上传 `.npy` / `.csv` 格式的 CSI 样本；
- 结果：动作类别、置信度、各类别置信度条形、CSI 信号热力图；
- 告警：判定为跌倒时显示红色告警横幅与三步处置流程（确认状况 → 联系家属/医护 → 必要时呼叫急救），可手动解除。

> 说明：网页判定输入是 WiFi-CSI 信号样本，不是视频画面；视觉摄像头方案需另搭模型，后续再接入。

## 6. 数据来源

- 基准代码：SenseFi（Patterns, 2023）https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark
- 数据集：Mendeley Data，DOI `10.17632/dzvgyxkx2f.1`
  - UT_HAR.zip（383 MB，本初版已使用，含 fall 类）
  - NTU-Fi_HAR.zip（约 4.7 GB，6 类含 fall，后续可接入）
  - NTU-Fi-HumanID.zip（约 2.8 GB，14 人步态，用于**跨人员**泛化实验）
  - Widardata.zip（约 1.1 GB，22 类手势，跨域实验参考）

## 7. 初版结果（UT-HAR 测试集，500 样本，CPU 训练 30 轮）

| 模型 | 整体准确率 | 跌倒召回率 | 跌倒精度 | 跌倒 F1 | 误报率 | 参数量 |
|------|-----------|-----------|---------|---------|--------|--------|
| LeNetCNN | 95.80% | 0.956 | 1.000 | 0.977 | 0.000 | 295,655 |
| MobileLiteCNN | 91.60% | 0.956 | 0.935 | 0.945 | 0.007 | 8,152 |

说明：

- 两个模型跌倒召回率一致（43/45 检出，2 例漏报）；MobileLite 参数量仅为 LeNet 的
  约 1/36，整体精度略低，适合边缘部署做轻量化对照。
- 该结果为**同环境**训练/测试划分下的基线，跨人员、跨房间泛化能力尚未验证，
  需按第 8 节后续实验评估。

## 8. 后续泛化实验计划（跨房间 / 跨人员）

1. **数据层面**：接入 NTU-Fi-HumanID（多人步态）与多房间采集数据；加入噪声、
   时间拉伸、幅度扰动等数据增强。
2. **特征层面**：相位校正、静态多径去除、PCA 提取运动主成分，剥离环境相关特征。
3. **模型层面**：引入域对抗 / 域泛化方法，学习与房间、人员无关的动作特征；
   增加跨人员留出（leave-one-subject-out）、跨房间留出（leave-one-room-out）评估。
4. **后处理**：滑动窗口连续判定，降低跌倒瞬时误报。

## 9. 已知局限

- 属于粗粒度姿态分类，不输出骨骼关键点；
- 当前为同环境训练/测试划分，跨域泛化能力需后续实验验证；
- CSI 受墙体遮挡、强多径环境影响，极端场景性能会下降。
