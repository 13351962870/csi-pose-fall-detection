# -*- coding: utf-8 -*-
"""生成《代码分版与改进效果验证报告》docx。"""
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = r"D:\基于CSI的人体姿态与跌倒检测研究"
B = os.path.join(ROOT, "versions", "_bench")
OUT = os.path.join(ROOT, "versions", "代码分版与改进效果验证报告.docx")


def load(name):
    with open(os.path.join(B, name), encoding="utf-8-sig") as f:
        return json.load(f)


v1 = load("v1.json")
v2 = load("v2.json")
f1 = load("funcs_v1.json")
f2 = load("funcs_v2.json")
thr = load("threshold.json")
c1 = load("cold_v1.json")
c2 = load("cold_v2.json")

doc = Document()
s = doc.sections[0]
s.page_width, s.page_height = Cm(21), Cm(29.7)
s.left_margin = s.right_margin = Cm(2.0)
s.top_margin = s.bottom_margin = Cm(1.9)

st = doc.styles["Normal"]
st.font.name = "宋体"
st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
st.paragraph_format.line_spacing = 1.45
st.paragraph_format.space_after = Pt(5)


def run(p, text, size=10.5, bold=False, color=None):
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.name = "微软雅黑"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    if color:
        r.font.color.rgb = RGBColor(*color)
    return r


def para(text, size=10.5, bold=False, indent=0.74, color=None):
    p = doc.add_paragraph()
    if indent:
        p.paragraph_format.first_line_indent = Cm(indent)
    run(p, text, size, bold, color)
    return p


def h(text, level=1):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14 if level == 1 else 10)
    p.paragraph_format.space_after = Pt(4)
    run(p, text, 14 if level == 1 else 11.5, True, (0x1F, 0x2A, 0x44))


def table(headers, rows, widths, font=9):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    hdr = t.rows[0].cells
    for i, x in enumerate(headers):
        hdr[i].text = ""
        run(hdr[i].paragraphs[0], x, font, True, (0xFF, 0xFF, 0xFF))
        tcPr = hdr[i]._tc.get_or_add_tcPr()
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
            p.paragraph_format.line_spacing = 1.15
            run(p, str(v), font)
    for i, w in enumerate(widths):
        for r in t.rows:
            r.cells[i].width = Cm(w)
    doc.add_paragraph()
    return t


# ---------------- 封面 ----------------
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(80)
run(p, "基于 WiFi-CSI 的人体姿态识别与跌倒检测", 19, True, (0x1F, 0x2A, 0x44))
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run(p, "代码分版与改进效果验证报告", 22, True, (0x2E, 0x6B, 0xC4))
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(12)
run(p, "v1 基线快照 → 6 处修正 → 指标、延迟、功能三类回归", 10.5, False, (0x6B, 0x72, 0x80))
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(50)
run(p, "代码：versions/v1_baseline　versions/v2_improved", 10, False, (0x33, 0x38, 0x42))
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
run(p, "脚本与原始数据：versions/_bench", 10, False, (0x33, 0x38, 0x42))
doc.add_page_break()

# ---------------- 结论 ----------------
h("一、一页结论")
para("1. 代码已经分成两套：v1_baseline 是中期汇报时的原样快照（34 个文件，一行未改），v2_improved 是改进版。两套共用同一份数据和权重，靠 CSI_ROOT 指回项目根，都能独立跑。")
para("2. v2 只动了 5 个文件、+70 / −28 行，全部是正确性与口径问题：注释与实现对齐、热力图轴修正、事件文件防丢、连续流默认值、未使用导入、阈值提常量。训练数学和模型结构一行没动。")
para("3. 指标逐位一致：LeNet 整体 95.80%、跌倒召回 95.6%、F1 0.977、误报 0；MobileLite 91.60%、95.6%、0.945、0.7%。参数量仍是 295,655 与 8,152。这说明改动没有碰推理链路，汇报里的数字不用改。")
para("4. 有三处可测的行为变化：坏事件文件不再被静默覆盖（v1 无留档，v2 有）；连续监测空参数从“必然报警”变成明确报错（v1 200，v2 400）；首个请求的耗时显示不再被冷启动污染（v1 多次运行 5.3–43.7 ms 抖动，v2 收敛到 1.0–1.6 ms）。")
para("5. 阈值实验是一个真实但有限的增量：MobileLite 把跌倒阈值从 0.5 降到 0.4，验证集误报 3→0、召回不变；迁移到测试集误报 3→2（0.66%→0.44%），召回仍 95.6%。")

# ---------------- 分版 ----------------
h("二、怎么分的版")
table(["目录", "内容", "用途"],
      [["versions/v1_baseline", "src、web、README、requirements、run_web.ps1、shape_check.py，原样复制", "答辩留档、diff 对照"],
       ["versions/v2_improved", "同上，含本次 6 处修正", "后续开发主线"],
       ["versions/_bench", "5 个对比脚本 + 6 份原始结果 json", "复现本节所有数字"]],
      [4.2, 8.6, 4.2])
para("两套代码都不含 Data 和 .venv。运行前设两个环境变量即可：CSI_ROOT 指向项目根（数据和权重都在那里），PYTHONPATH 指向要跑的那一版代码根。具体命令见 CHANGELOG.md 第 2 节。")

# ---------------- 问题与改动 ----------------
h("三、问题清单与改动位置")
rows = [
    ["1", "归一化注释写“逐样本”，实现是整个划分共用极值", "src/dataset.py 10–11、30", "注释改成“划分级全局 min/max”，数学不动", "指标逐位一致"],
    ["2", "网页端单样本归一化与训练口径不同，注释含糊", "web/app.py 97–98", "docstring 写明差异与原因", "代码审阅"],
    ["3", "热力图轴与刻度反了：125 行是时间、90 列是子载波", "web/static/app.js 335–354", "横轴标子载波、纵轴标时间，轴标题对调", "返回 (125,90)、页面核对"],
    ["4", "MobileLite 注释里的特征图尺寸是旧参数的", "src/models.py 68–74", "改成 16×84×84 / 16×42×42 / 32×21×20 / 32×10×10 / 64×5×5", "逐层打印形状"],
    ["5", "events.json 解析失败返回空，下一次写事件覆盖原文件", "web/app.py 186–199", "坏文件改名留档 + tmp/os.replace 原子写", "两个坏文件用例"],
    ["6", "连续监测不传样本时默认塞一条跌倒样本，必然报警", "web/app.py 492–494", "改为 400 并提示先选片段", "test_client 对比"],
    ["7", "未使用导入 glob", "src/dataset.py 14", "删除", "全文无引用"],
    ["8", "阈值 0.5 是散落魔法数字", "web/app.py 486、src/config.py", "提到 config.FALL_THRESHOLD", "扫描结果见第五节"],
]
table(["#", "问题", "位置（v1）", "改法（v2）", "怎么验证"], rows, [0.8, 5.2, 4.0, 6.4, 2.6], font=8.5)

# ---------------- 指标 ----------------
h("四、指标回归：改完一字不差")
m1, m2 = v1["models"], v2["models"]
rows = []
for name, label in (("lenet", "LeNetCNN"), ("mobilelite", "MobileLiteCNN")):
    for tag, m in (("v1", m1[name]), ("v2", m2[name])):
        rows.append([label, tag, f'{m["accuracy"]*100:.2f}%', f'{m["fall_recall"]*100:.1f}%',
                     f'{m["fall_precision"]*100:.1f}%', f'{m["fall_f1"]:.3f}',
                     f'{m["false_alarm_rate"]*100:.1f}%', f'{m["params"]:,}'])
table(["模型", "版本", "整体准确率", "跌倒召回", "跌倒精度", "跌倒 F1", "误报率", "参数量"],
      rows, [3.4, 1.4, 2.4, 2.2, 2.2, 2.0, 2.0, 2.6], font=9)
para("测试集 500 条，两个模型在 v1 与 v2 上的四项指标、混淆矩阵、参数量全部相同。也就是说，这次改的是“说得对不对、写得稳不稳”，不是“准不准”，所以中期汇报里的数字不需要重跑、也不需要改口径。")

# ---------------- 延迟 ----------------
h("五、延迟：首个请求的显示值不再抖")
rows = [
    ["v1", f'{c1["first_reported_latency_ms"]:.2f} ms（多次运行 5.3–43.7）', "1.3–1.4 ms"],
    ["v2", f'{c2["first_reported_latency_ms"]:.2f} ms（多次运行 1.0–1.6）', "1.3 ms"],
]
table(["版本", "首个请求自报 latency_ms", "稳态 p50（单样本）"], rows, [2.2, 8.0, 5.0], font=9)
para("原因很直接：v1 的计时区间包住了第一次前向，算子选择和内存分配的一次性开销都算进了页面上的那个数；v2 在模型加载后先空跑 3 次，把一次性开销挪出计时区间，同时把接口返回值拆成 latency_ms（纯前向）和 request_ms（整个请求），两个口径都能说清。")
para("需要说明的是，稳态本身没变快——本次没有做任何推理优化，1 ms 级已经接近 CPU 单样本的极限。改的是“测量是否可信”。")

# ---------------- 功能 ----------------
h("六、功能回归：三处行为确实变了")
e1, e2 = f1["corrupt_events"], f2["corrupt_events"]
rows = [
    ["事件文件：截断的 JSON", "无留档，原字节丢失", f'留档（{e2["truncated"]["backup_written"]}）'],
    ["事件文件：合法 JSON 但结构不对", "无留档，下一次写入覆盖", f'留档且可解析（{e2["wrong_type"]["backup_parseable"]}）'],
    ["连续监测：不传片段", f'HTTP {f1["stream_default"]["status"]}，静默跑默认样本',
     f'HTTP {f2["stream_default"]["status"]}，提示“请先选择至少一段 CSI 片段”'],
    ["热力图返回形状", f'{f1["heatmap"]["shape"]}', f'{f2["heatmap"]["shape"]}（轴标签已改）'],
    ["12 个接口冒烟", "—", "全部 200"],
]
table(["用例", "v1 行为", "v2 行为"], rows, [5.4, 6.4, 6.0], font=9)
para("事件库那两个用例最值得讲：v1 的 _load_events 遇到坏文件返回空列表，紧接着 record_event 把空列表加一条写回去，原来 300 条历史就没了；v2 先把坏文件改名留档再写新文件，历史至少还在地上。")

# ---------------- 阈值 ----------------
h("七、阈值实验：一个有限但真实的增量")
ml = thr["mobilelite"]
rows = []
for r in ml["val_sweep"]:
    if r["thr"] in (0.3, 0.35, 0.4, 0.5, 0.6):
        rows.append([f'{r["thr"]:.2f}', f'{r["recall"]*100:.1f}%', f'{r["precision"]*100:.1f}%',
                     f'{r["far"]*100:.2f}%', f'{r["fp"]}'])
table(["验证集阈值", "跌倒召回", "跌倒精度", "误报率", "误报数"], rows, [3.0, 3.2, 3.2, 3.2, 3.0], font=9)
t0, tc = ml["test_at_0"], ml["test_at_chosen"]
para(f'验证集 496 条：阈值 0.5 时 3 个误报，降到 0.4 后误报 0、召回不变（41/44）。搬到测试集 500 条：误报 {t0["fp"]}→{tc["fp"]}，误报率 {t0["far"]*100:.2f}%→{tc["far"]*100:.2f}%，召回保持 {tc["recall"]*100:.1f}%（43/45）。')
para("结论要说得保守：验证集上“归零”的效果只迁移过来一半，说明 496 条验证集不足以定死一个阈值。所以 v2 只把 0.5 提成常量、并在注释里写了 0.4 这个候选，没有直接把线上的默认值改掉——那要等更大规模的数据。")

# ---------------- 未做 ----------------
h("八、这次没做的四件事")
for t in [
    "归一化的数学没改。改成“只用训练集统计量”方法上更干净，但会让现有权重面对新的输入分布，必须重训，95.80% / 91.60% 会变，留到下一阶段和跨域实验一起做。",
    "事件库还是 JSON + 进程内锁。原子写解决了“写一半”和“坏文件覆盖”，但多 worker 部署仍会互相覆盖，换 sqlite3 是下一步。",
    "热力图还是原始 CSI 幅度，不是模型注意力。换 Grad-CAM 属于新增功能，不在“修 bug”的范围。",
    "连续流仍是样本拼接的模拟流，真实采集要接网卡。",
]:
    p = doc.add_paragraph(t, style="List Bullet")
    p.paragraph_format.line_spacing = 1.4

# ---------------- 复现 ----------------
h("九、复现命令")
for t in [
    '$env:CSI_ROOT = "D:\\基于CSI的人体姿态与跌倒检测研究"',
    '$env:PYTHONPATH = "$env:CSI_ROOT\\versions\\v2_improved"',
    '& "$env:CSI_ROOT\\.venv\\Scripts\\python.exe" "$env:CSI_ROOT\\versions\\_bench\\bench_model.py" "$env:CSI_ROOT\\versions\\_bench\\v2.json"',
    '& "$env:CSI_ROOT\\.venv\\Scripts\\python.exe" "$env:CSI_ROOT\\versions\\_bench\\bench_funcs.py" v2 "$env:CSI_ROOT\\versions\\_bench\\funcs_v2.json"',
    '& "$env:CSI_ROOT\\.venv\\Scripts\\python.exe" "$env:CSI_ROOT\\versions\\_bench\\threshold_scan.py" "$env:CSI_ROOT\\versions\\_bench\\threshold.json"',
]:
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.6)
    p.paragraph_format.line_spacing = 1.2
    run(p, t, 8.5, False, (0x33, 0x38, 0x42))

doc.save(OUT)
print("saved", OUT, os.path.getsize(OUT))
