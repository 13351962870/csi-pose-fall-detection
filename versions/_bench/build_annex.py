# -*- coding: utf-8 -*-
"""生成《四层架构·代码映射与三人分工》附件。"""
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

OUT = r"D:\基于CSI的人体姿态与跌倒检测研究\versions\四层架构_代码映射与三人分工.docx"

doc = Document()
s = doc.sections[0]
s.page_width, s.page_height = Cm(21), Cm(29.7)
s.left_margin = s.right_margin = Cm(1.9)
s.top_margin = s.bottom_margin = Cm(1.8)

st = doc.styles["Normal"]
st.font.name = "宋体"
st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
st.paragraph_format.line_spacing = 1.4
st.paragraph_format.space_after = Pt(5)


def run(p, text, size=10.5, bold=False, color=None, mono=False):
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.name = "Consolas" if mono else "微软雅黑"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    if color:
        r.font.color.rgb = RGBColor(*color)
    return r


def para(text, size=10.5, bold=False, indent=0.74):
    p = doc.add_paragraph()
    if indent:
        p.paragraph_format.first_line_indent = Cm(indent)
    run(p, text, size, bold)
    return p


def h(text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level == 1 else 9)
    p.paragraph_format.space_after = Pt(4)
    run(p, text, 14 if level == 1 else 11.5, True, (0x1F, 0x2A, 0x44))


def table(headers, rows, widths, font=8.8):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, x in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = ""
        run(c.paragraphs[0], x, font, True, (0xFF, 0xFF, 0xFF))
        tcPr = c._tc.get_or_add_tcPr()
        sh = OxmlElement("w:shd")
        sh.set(qn("w:val"), "clear")
        sh.set(qn("w:fill"), "2E6BC4")
        tcPr.append(sh)
    for row in rows:
        cells = t.add_row().cells
        for c, v in zip(cells, row):
            c.text = ""
            p = c.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.1
            run(p, str(v), font)
    for i, w in enumerate(widths):
        for r in t.rows:
            r.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


# ---------- 封面 ----------
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(50)
run(p, "四层架构 · 代码映射 · 改进闭环 · 三人分工", 18, True, (0x1F, 0x2A, 0x44))
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run(p, "配套《代码分版与改进效果验证报告》使用", 10, False, (0x6B, 0x72, 0x80))

# ---------- 一、映射 ----------
h("一、四个层面分别对应哪些 .py")
para("对照汇报第 12 页的四层架构图，把每一层落到具体文件上。先说结论：感知层在代码里没有对应的 .py，这不是漏写，是这一层目前由公开数据集和外部采集工具承担，我们自己的代码是从数据层开始的。")

table(
    ["层面", "汇报里的职责", "对应文件（行数）", "落到代码里的实际形态"],
    [
        ["感知层", "WiFi-CSI 采集，子载波幅度/相位，时间×子载波二维图",
         "无自写 .py", "项目里没有 pcap / csitool / socket 相关代码；数据来自 UT-HAR 公开集。沾边的只有 export_samples.py（切样本）和 app.py 的 /api/stream（拼模拟流）"],
        ["数据层", "UT-HAR 数据集、清洗归一化、滑窗切片、训练/验证/测试划分",
         "config.py 30\n dataset.py 68\n export_samples.py 56", "config 管路径/类别/超参；dataset 读 npy、reshape 成 (N,1,250,90)、min-max、组 DataLoader；export_samples 每类切 2 条给网页"],
        ["模型层", "LeNetCNN / MobileLiteCNN，输出 7 类概率",
         "models.py 100\n train.py 102\n metrics.py 80\n predict.py 63", "models 两个网络 + 工厂；train 训练/验证/测试主流程与权重存盘；metrics 混淆矩阵与每类指标；predict 命令行推理与告警"],
        ["应用层", "五页签、12 个接口、单样本/批量/连续监测、告警落库与处置",
         "app.py 610\n build_metrics.py 105\n 前端 index.html / app.js / style.css", "app 十二个接口与事件库；build_metrics 预计算 metrics.json；前端只调接口、自己画图"],
    ],
    [1.8, 4.6, 3.6, 7.0], font=8.6)
para("Python 合计 1,214 行，其中模型层 345 行、数据层 154 行、应用层 715 行；前端 2,036 行不计入 Python。")

# ---------- 二、闭环 ----------
h("二、按层走一遍：问题 → 改代码 → 测性能 → 看效果")

h("1. 感知层：没有代码，但有一处“说得不对”", 2)
para("问题：这一层没写采集，界面上的连续监测是把样本首尾拼成一条流。更麻烦的是 v1 的默认参数会自动塞一条跌倒样本，任何人点“运行”都必然在第 9 窗报警，看起来像结果写死。")
para("改动：不动数学，改口径——app.py 492–494 从不传片段就默认取跌倒样本，改成返回 400 并提示“请先选择至少一段 CSI 片段”；页面上不出现任何“实时采集”字样。")
para("测试：test_client 打空请求。v1 返回 200 并直接给出告警；v2 返回 400 并带提示文案。")
para("效果：演示时不会再出现“点一下必然报警”的观感，答辩口径也站得住——这一层确实还没接，接真实网卡放进下一阶段。")

h("2. 数据层：注释与实现说岔了", 2)
para("问题：dataset.py 第 10–11 行写“每张图做 min-max”，第 30 行注释写“逐样本”，实际第 31–32 行取的是整个划分的 min/max，三个划分各用各的一组极值。另外第 14 行 import glob 全文没用到。")
para("改动：模块说明改成“每个划分各自用全局 min/max”，注释同步改口；删掉 glob。归一化的数学一行没动——动它会让已训好的权重面对新分布，必须重训，95.80% 会变。")
para("测试：两版各跑测试集 500 条，比对准确率、跌倒召回/精度/F1/误报率、混淆矩阵、参数量。")
para("效果：全部逐位一致（LeNet 95.80% / F1 0.977，MobileLite 91.60% / 0.945）。改的是“老师问起来能不能答对”，不是精度。")

h("3. 模型层：注释里的特征图尺寸是旧参数的", 2)
para("问题：models.py 第 68–74 行注释写 16×82×45、16×41×22、32×20×11，照第 69–75 行的真实参数算不出来。这是改了通道和核大小、没回改注释留下的。")
para("改动：按实算改成 16×84×84 → 16×42×42 → 32×21×20 → 32×10×10 → 64×5×5。")
para("测试：构造 (1,1,250,90) 逐层打印形状，再统计可训练参数量。")
para("效果：尺寸链自洽，MobileLite 仍是 8,152、LeNet 295,655；现场被要求“算一遍”时逐层对得上。")

h("4. 应用层：三个真 bug 加一处测量口径", 2)
para("问题一，热力图轴反了：后端返回的矩阵是 125 行（时间）× 90 列（子载波），前端横轴标 0–250 帧、纵轴标 0–90 子载波。问题二，events.json 解析失败时返回空列表，紧接着写事件把原文件覆盖，300 条历史一次清零。问题三，首个请求把冷启动算进 latency_ms，页面上那个数会在 5–44 ms 之间跳。")
para("改动：app.js 335–354 横纵轴与标签对调；app.py 186–199 坏文件改名留档 events.json.corrupt-<时间戳>.json，写盘改 tmp + os.replace 原子写；get_model 加载后空跑 3 次 warmup，/api/predict 增加 request_ms 区分“纯前向”和“整个请求”；阈值 0.5 提成 config.FALL_THRESHOLD。")
para("测试：12 个接口冒烟（全 200）；两个坏文件用例；空参数请求；热力图返回形状；冷启动连续 20 次计时。")
para("效果：坏文件有留档、历史不再被静默覆盖；首个请求自报延迟从 5.3–43.7 ms 收敛到 1.0–1.6 ms，稳态仍 1.3 ms；页面轴标与数据一致。")

# ---------- 三、分工 ----------
h("三、把改进点分给三个人")
para("分工按“谁长期维护这块代码谁改”来切，不按层平均切。三个人改的文件不重叠，可以并行，合的时候只对接口。")

h("1. 本次已完成的 6 处（合计 5 人日）", 2)
table(["#", "改进点", "文件", "负责人", "人日", "验收"],
      [["1", "归一化注释与实现对齐", "src/dataset.py", "甲", "0.3", "指标逐位一致"],
       ["2", "删除未使用导入 glob", "src/dataset.py", "甲", "0.1", "全文无引用"],
       ["3", "阈值扫描并提成 config 常量", "web/app.py、src/config.py、_bench", "甲", "1.1", "扫描表 + 结论"],
       ["4", "MobileLite 注释尺寸修正", "src/models.py", "乙", "0.4", "逐层形状打印"],
       ["5", "逐层形状/参数量回归脚本", "_bench", "乙", "0.6", "8,152 与 295,655 复现"],
       ["6", "热力图轴修正", "web/static/app.js", "丙", "0.5", "页面目视 + (125,90)"],
       ["7", "事件库坏文件留档 + 原子写", "web/app.py", "丙", "1.0", "两个坏文件用例"],
       ["8", "连续流默认值改显式报错", "web/app.py", "丙", "0.2", "200→400"],
       ["9", "warmup + request_ms 双口径", "web/app.py", "丙", "0.8", "冷启动 1.0–1.6 ms"]],
      [0.8, 6.2, 5.2, 1.6, 1.4, 3.4], font=8.6)
para("甲 1.5 人日、乙 1.0 人日、丙 2.5 人日。丙偏重，是因为三个真 bug 都在 app.py；这一块的替代做法是把事件库那条分给甲，两人各 2 人日出头。")

h("2. 下一阶段每人可接的活（合计 15 人日，一周并行）", 2)
table(["负责人", "可接的改进点", "文件", "人日", "产出"],
      [["甲（数据与训练）", "归一化改为训练集统计量 + 重训两模型；跨人员/跨房间留出划分", "dataset.py、train.py、config.py", "5", "新权重 + 跨域指标表"],
       ["乙（模型与评估）", "弱类别加权 / focal loss；Grad-CAM 替换原始热力图", "models.py、metrics.py、app.py 的 heatmap 段", "5", "新指标 + 可解释性图"],
       ["丙（后端与前端）", "事件库换 sqlite；app.py 拆 blueprint 并合并重复的归一化；页面加“模拟流”角标、补 README 接口清单", "app.py、app.js、README", "5", "可多 worker 部署的后端"]],
      [3.0, 8.4, 5.0, 1.4, 4.0], font=8.6)
para("依赖关系只有两条：甲的重训出结果之前，乙的弱类别实验没有可比基线；乙的 Grad-CAM 上线之后，丙再替换热力图数据源。其余互不阻塞。")

h("3. 排期建议", 2)
para("第 1 天：三人各自拉 v2 分支、跑通 bench_model 与 bench_funcs，确认基线数字（95.80 / 91.60、1.3 ms）。")
para("第 2–4 天：甲重训、乙做损失函数实验、丙改 sqlite 与 blueprint，中间不对齐，各跑各的脚本。")
para("第 5 天：合并，跑一次全量回归（指标、延迟、12 接口），把新数字写进报告第五节和第六节。")

doc.save(OUT)
print("saved", OUT, os.path.getsize(OUT))
