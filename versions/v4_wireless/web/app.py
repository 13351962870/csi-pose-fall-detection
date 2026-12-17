# -*- coding: utf-8 -*-
"""老年人跌倒智能监测 —— Web 后端（Flask + 已有 CSI 模型）。

启动（项目根目录）::

    .venv\\Scripts\\python.exe -m web.app

接口一览:
    GET    /                     页面
    GET    /api/health           运行状态（设备 / 模型是否就绪 / 样本数）
    GET    /api/models           模型元信息（参数量 / 指标）
    GET    /api/metrics          测试集完整指标（混淆矩阵 / 每类 P-R-F1 / 跌倒二分类）
    GET    /api/samples          示例样本清单
    POST   /api/predict          单样本推理（sample_id 或上传 file，model 可选 lenet/mobilelite）
    POST   /api/compare          同一样本双模型对比
    POST   /api/predict-batch    批量推理（多个 sample_id 或多个 files）
    POST   /api/stream           连续滑窗监测演示（拼接样本 → 逐窗推理 → 连续 K 窗才告警）
    GET    /api/events           告警事件列表
    POST   /api/events/<id>/ack  确认处置某个事件
    POST   /api/events/clear     清空事件
    GET    /api/events/export    导出事件 CSV
"""
import csv
import io
import json
import os
import sys
import threading
import time
import uuid
from datetime import datetime

import numpy as np
import torch
from flask import Flask, Response, jsonify, render_template, request

# 项目根目录加入路径，便于引用 src
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from src import config  # noqa: E402
from src import notify, security  # noqa: E402
from src.dataset import doppler_channel  # noqa: E402
from src.models import build_model, count_parameters  # noqa: E402
from src.csi_capture import WINDOW as CSI_WINDOW, live_available  # noqa: E402

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(WEB_DIR, "samples")
# v2：权重跟随数据根（config.ROOT_DIR 支持 CSI_ROOT），版本目录不必再拷贝一份权重
# v3：支持 CSI_CKPT 指定权重目录，便于 v3 权重与 v2 隔离、A/B 演示互不影响
CKPT_DIR = os.environ.get("CSI_CKPT") or os.path.join(config.ROOT_DIR, "checkpoints_1ch")   # 线上单模型：幅度流
CKPT_DUAL_DIR = os.environ.get("CSI_CKPT_DUAL") or os.path.join(config.ROOT_DIR, "checkpoints")  # 双通道权重
CKPT_1CH_DIR = CKPT_DIR
METRICS_PATH = os.path.join(WEB_DIR, "metrics.json")
EVENTS_PATH = os.path.join(WEB_DIR, "events.json")
SELFTEST_PATH = os.path.join(WEB_DIR, "selftest.json")

app = Flask(__name__)
app.config["JSON_AS_ASCII"] = False
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_models = {}  # 模型缓存
_lock = threading.Lock()  # 事件文件读写锁
START_TS = time.time()

# v4：实体设备实时接入的环形缓冲（默认 250 帧一个窗口）
_live = {"frames": [], "source": None, "device": None, "updated": 0.0,
         "prediction": None, "history": [], "fall_streak": 0}
_live_lock = threading.Lock()

# v4：信道指纹注册库（进程内，重启后可在网页重新注册）
_registry = security.LinkRegistry("客厅-AP↔接收端")
_security_meta = {"registered_at": None, "registered_windows": 0, "attacks": []}

# 场景转移先验：P(下一步动作 | 当前动作)。演示脚本来自居家作息常识，不是训练所得，
# 页面上明确标注"场景先验"，与模型后验做一次边缘化后再给"下一步"概率。
NEXT_PRIOR = {
    "walk":     {"walk": 0.46, "sit down": 0.14, "stand up": 0.05, "pickup": 0.13,
                 "run": 0.08, "fall": 0.12, "lie down": 0.02},
    "sit down": {"sit down": 0.42, "stand up": 0.30, "walk": 0.10, "pickup": 0.10,
                 "run": 0.01, "fall": 0.06, "lie down": 0.01},
    "stand up": {"stand up": 0.30, "walk": 0.45, "sit down": 0.10, "pickup": 0.07,
                 "run": 0.01, "fall": 0.06, "lie down": 0.01},
    "lie down": {"lie down": 0.55, "stand up": 0.22, "fall": 0.10, "walk": 0.08,
                 "sit down": 0.03, "pickup": 0.01, "run": 0.01},
    "fall":     {"fall": 0.50, "lie down": 0.30, "stand up": 0.12, "sit down": 0.04,
                 "walk": 0.02, "pickup": 0.01, "run": 0.01},
    "pickup":   {"pickup": 0.30, "walk": 0.40, "stand up": 0.18, "sit down": 0.06,
                 "run": 0.01, "fall": 0.04, "lie down": 0.01},
    "run":      {"run": 0.45, "walk": 0.30, "fall": 0.14, "stand up": 0.04,
                 "sit down": 0.03, "pickup": 0.02, "lie down": 0.02},
}

VALID_MODELS = ("fusion", "lenet", "mobilelite")
MODEL_DISPLAY = {"fusion": "三流融合", "lenet": "LeNetCNN", "mobilelite": "MobileLiteCNN"}
# 融合权重由 bench/fusion_eval.py 在**验证集**上网格搜索得到，测试集只用来报数
FUSION_WEIGHTS = {"mobilelite_1ch": 0.25, "lenet_1ch": 0.50, "lenet_2ch": 0.25}
CLASS_CN = {
    "lie down": "躺下",
    "fall": "跌倒",
    "walk": "走路",
    "pickup": "捡起",
    "run": "跑步",
    "sit down": "坐下",
    "stand up": "站起",
}


# ---------------------------------------------------------------- 基础工具


class FusionEnsemble(torch.nn.Module):
    """三流融合：三个模型各自出概率，按权重加权平均，再取对数当"伪 logits"。

    为什么用概率平均而不是拼接特征：三个模型输入通道不同（1 通道纯幅度 / 2 通道
    幅度+多普勒），特征空间不对齐，能对齐的只有"对 7 个类别的判断"。取对数是为了
    让 security.py 里的 FGSM/PGD 能照常对 forward 求梯度（softmax(log p) 就是 p 本身）。
    """

    def __init__(self, members):
        super().__init__()
        self.ensemble = torch.nn.ModuleList([m for m, _c, _w in members])
        self.chans = [c for _m, c, _w in members]
        self.weights = [w for _m, _c, w in members]

    def forward(self, x):
        acc = None
        for m, c, w in zip(self.ensemble, self.chans, self.weights):
            p = torch.softmax(m(x[:, :c]), dim=1) * w
            acc = p if acc is None else acc + p
        return torch.log(acc.clamp_min(1e-8))


def _load_ckpt(arch: str, channels: int, ckpt_dir: str, key: str, wrap: bool = False):
    """加载单个权重（key 用来区分同名骨干的不同通道版本）。wrap=True 时套一层通道裁剪。"""
    if key not in _models:
        ckpt = os.path.join(ckpt_dir, f"{arch}_uthar.pt")
        if not os.path.exists(ckpt):
            raise FileNotFoundError(f"缺少权重 {ckpt}")
        model = build_model(arch, config.NUM_CLASSES, in_channels=channels)
        model.load_state_dict(torch.load(ckpt, map_location=_device))
        model.to(_device).eval()
        if wrap and channels < config.INPUT_SHAPE[0]:
            model = ChannelSlice(model, channels).to(_device).eval()
            dummy_ch = config.INPUT_SHAPE[0]
        else:
            dummy_ch = channels
        with torch.no_grad():
            dummy = torch.zeros((1, dummy_ch, *config.INPUT_SHAPE[1:]), dtype=torch.float32, device=_device)
            for _ in range(2):
                model(dummy)
        _models[key] = model
    return _models[key]


class ChannelSlice(torch.nn.Module):
    """把 (N, 2, 250, 90) 输入裁到模型需要的通道数。

    这样单通道（幅度流）模型也能直接吃统一的两通道张量，推理、攻击、防御
    全链路都不用改代码——攻击模块照旧对 2 通道张量求梯度。
    """

    def __init__(self, inner: torch.nn.Module, channels: int):
        super().__init__()
        self.inner = inner
        self.channels = channels

    def forward(self, x):
        return self.inner(x[:, : self.channels])


def get_model(name: str):
    if name == "fusion":
        if "fusion" not in _models:
            w = FUSION_WEIGHTS
            members = [
                (_load_ckpt("mobilelite", 1, CKPT_1CH_DIR, "fusion:mobilelite@1ch"), 1, w["mobilelite_1ch"]),
                (_load_ckpt("lenet", 1, CKPT_1CH_DIR, "fusion:lenet@1ch"), 1, w["lenet_1ch"]),
                (_load_ckpt("lenet", 2, CKPT_DUAL_DIR, "fusion:lenet@2ch"), 2, w["lenet_2ch"]),
            ]
            model = FusionEnsemble(members).to(_device).eval()
            with torch.no_grad():
                dummy = torch.zeros((1, *config.INPUT_SHAPE), dtype=torch.float32, device=_device)
                for _ in range(2):
                    model(dummy)
            _models["fusion"] = model
        return _models["fusion"]
    return _load_ckpt(name, 1, CKPT_DIR, f"{name}@1ch", wrap=True)


def load_manifest():
    with open(os.path.join(SAMPLE_DIR, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, encoding="utf-8") as f:
            return json.load(f)
    return None


def preprocess(array: np.ndarray) -> torch.Tensor:
    """把单条原始 CSI 整理成模型输入 (1, C, 250, 90)。

    C=2（v4 默认）：通道 0 幅度，通道 1 瞬时多普勒，与训练时的 dataset.py 同一套算法。
    C=1：只保留幅度，用于和 v3 的单通道基线对照。
    上传的样本没有划分上下文，只能就地 min-max 归一化（与训练"整个划分共用极值"
    的口径差异在 README 里写明）。
    """
    array = np.asarray(array).astype(np.float32)
    if array.ndim == 3:
        array = array[0]
    if array.shape != (250, 90):
        array = array.reshape(250, 90)
    dmin, dmax = array.min(), array.max()
    amp = (array - dmin) / (dmax - dmin + 1e-8)
    return _amp_to_tensor(amp)


def _amp_to_tensor(amp: np.ndarray) -> torch.Tensor:
    """已归一化的幅度 (250,90) → (1, C, 250, 90)。"""
    amp = np.asarray(amp, dtype=np.float32).reshape(250, 90)
    if config.INPUT_SHAPE[0] == 1:
        return torch.from_numpy(amp).reshape(1, 1, 250, 90)
    dop = doppler_channel(amp[None])[0]
    return torch.from_numpy(np.stack([amp, dop], axis=0))[None]


def preprocess_batch(arrays) -> torch.Tensor:
    """多个 (250,90) 阵列 → (N,1,250,90) 张量（逐个归一化）。"""
    tensors = [preprocess(a) for a in arrays]
    return torch.cat(tensors, dim=0)


def read_upload(file_storage) -> np.ndarray:
    """读取上传的 .npy 或 .csv CSI 文件。"""
    filename = file_storage.filename or ""
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".npy":
        return np.load(file_storage)
    if ext == ".csv":
        return np.genfromtxt(file_storage, delimiter=",")
    raise ValueError("仅支持 .npy 或 .csv 格式的 CSI 样本文件")


@torch.no_grad()
def predict_batch(arrays, model_name: str = "lenet"):
    """批量推理，返回逐样本结果字典列表（含 heatmap）。"""
    tensor = preprocess_batch(arrays).to(_device)
    model = get_model(model_name)
    t0 = time.perf_counter()
    logits = model(tensor)
    elapsed = (time.perf_counter() - t0) * 1000

    probs_all = torch.softmax(logits, dim=1).cpu().numpy()
    heat_all = tensor[:, 0, :, :].cpu().numpy()[:, ::2, :]
    results = []
    for i in range(len(arrays)):
        probs = probs_all[i]
        pred_idx = int(probs.argmax())
        results.append(
            {
                "predicted": config.UT_HAR_CLASSES[pred_idx],
                "predicted_cn": CLASS_CN.get(config.UT_HAR_CLASSES[pred_idx], ""),
                "predicted_idx": pred_idx,
                "confidence": float(probs[pred_idx]),
                "is_fall": pred_idx == config.FALL_LABEL,
                "fall_prob": float(probs[config.FALL_LABEL]),
                "scores": [
                    {
                        "class": config.UT_HAR_CLASSES[k],
                        "cn": CLASS_CN.get(config.UT_HAR_CLASSES[k], ""),
                        "prob": float(probs[k]),
                    }
                    for k in range(config.NUM_CLASSES)
                ],
                "heatmap": heat_all[i].tolist(),
                "model": model_name,
            }
        )
    return results, elapsed


@torch.no_grad()
def predict(array: np.ndarray, model_name: str = "lenet"):
    result, elapsed = predict_batch([array], model_name)
    result = result[0]
    result["latency_ms"] = elapsed
    return result


# ---------------------------------------------------------------- 事件存储


def _quarantine_events(reason):
    """把不可用的 events.json 改名留档，返回空列表，避免后续回写把原内容覆盖。"""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    bad_path = f"{EVENTS_PATH}.corrupt-{stamp}.json"
    try:
        os.replace(EVENTS_PATH, bad_path)
        app.logger.warning("events.json %s，原文件已备份到 %s", reason, bad_path)
    except OSError:
        pass
    return []


def _load_events():
    if not os.path.exists(EVENTS_PATH):
        return []
    try:
        with open(EVENTS_PATH, encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return _quarantine_events("解析失败")
    if not isinstance(data, list):
        return _quarantine_events("不是事件数组")
    return data


def _save_events(events):
    """原子写：先写临时文件再 os.replace，避免写到一半断电/中断留下半截 JSON。"""
    tmp_path = f"{EVENTS_PATH}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(events, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, EVENTS_PATH)


def record_event(*, source, model_name, predicted, predicted_cn, confidence, detail=""):
    """跌倒判定成立时写一条告警事件。"""
    event = {
        "id": uuid.uuid4().hex[:8],
        "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "model": model_name,
        "model_display": MODEL_DISPLAY.get(model_name, model_name),
        "predicted": predicted,
        "predicted_cn": predicted_cn,
        "confidence": round(float(confidence), 4),
        "detail": detail,
        "status": "待处置",
    }
    with _lock:
        events = _load_events()
        events.insert(0, event)
        _save_events(events[:300])
    # v4：告警真正下发到护士站/家属/灯控等设备，逐条记录送达结果
    try:
        event["deliveries"] = notify.dispatch(event)
    except Exception as e:  # noqa: BLE001
        event["deliveries"] = [{"device": "下发模块", "ok": False, "status": "error", "error": str(e)}]
    return event


# ---------------------------------------------------------------- 页面与元信息


@app.route("/")
def index():
    return render_template(
        "index.html",
        classes=config.UT_HAR_CLASSES,
        class_cn=CLASS_CN,
        fall_label=config.FALL_LABEL,
    )


@app.route("/api/health")
def api_health():
    ckpt_status = {
        name: os.path.exists(os.path.join(CKPT_DIR, f"{name}_uthar.pt")) for name in ("lenet", "mobilelite")
    }
    ckpt_status["fusion"] = all([
        os.path.exists(os.path.join(CKPT_1CH_DIR, "mobilelite_uthar.pt")),
        os.path.exists(os.path.join(CKPT_1CH_DIR, "lenet_uthar.pt")),
        os.path.exists(os.path.join(CKPT_DUAL_DIR, "lenet_uthar.pt")),
    ])
    return jsonify(
        {
            "ok": True,
            "device": str(_device),
            "torch": torch.__version__,
            "loaded": sorted(_models.keys()),
            "ckpt": ckpt_status,
            "samples": len(load_manifest()),
            "events": len(_load_events()),
            "uptime_s": round(time.time() - START_TS, 1),
            "metrics_ready": os.path.exists(METRICS_PATH),
            "channels": list(config.CHANNELS),
            "input_shape": list(config.INPUT_SHAPE),
            "wireless": config.WIRELESS,
            "mode": "live" if live_available() else "sample",
            "live_frames": len(_live["frames"]),
        }
    )


@app.route("/api/capture")
def api_capture():
    """v3：感知层状态。live=True 表示 5500 端口真有 CSI 源，否则走样本回退模式。"""
    live = live_available()
    return jsonify(
        {
            "live": bool(live),
            "mode": "live" if live else "sample",
            "window": CSI_WINDOW,
            "input_shape": list(config.INPUT_SHAPE),
            "hint": "未检测到 CSI 数据源，连续监测使用样本拼接流" if not live else "实采模式",
        }
    )


@app.route("/api/models")
def api_models():
    metrics = load_metrics() or {"models": {}}
    out = []
    for name in VALID_MODELS:
        m = metrics.get("models", {}).get(name, {})
        if not m:
            # 没有 metrics.json 时退化为仅报参数量
            if name == "fusion":
                params = sum(
                    int(count_parameters(build_model(a, config.NUM_CLASSES, in_channels=c)))
                    for a, c in (("mobilelite", 1), ("lenet", 1), ("lenet", 2))
                )
                out.append({"key": name, "name": MODEL_DISPLAY[name], "params": params})
                continue
            model = build_model(name, config.NUM_CLASSES)
            out.append({"key": name, "name": MODEL_DISPLAY[name], "params": int(count_parameters(model))})
            continue
        out.append(
            {
                "key": name,
                "name": m["name"],
                "params": m["params"],
                "accuracy": m["accuracy"],
                "fall": m["fall"],
                "latency_ms": m.get("latency_ms"),
                "samples": m.get("samples"),
            }
        )
    return jsonify({"models": out})


@app.route("/api/metrics")
def api_metrics():
    metrics = load_metrics()
    if metrics is None:
        return jsonify({"error": "metrics.json 不存在，请先运行 web/build_metrics.py"}), 404
    return jsonify(metrics)


@app.route("/api/selftest")
def api_selftest():
    """网页全功能自测结果（由 selftest_web.py 生成 web/selftest.json）。"""
    if not os.path.exists(SELFTEST_PATH):
        return jsonify({"error": "尚无自测报告，请先运行 selftest_web.py"}), 404
    with open(SELFTEST_PATH, encoding="utf-8") as f:
        data = json.load(f)
    data["generated_at"] = time.strftime(
        "%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(SELFTEST_PATH))
    )
    return jsonify(data)


@app.route("/api/samples")
def api_samples():
    manifest = load_manifest()
    for item in manifest:
        item["cn"] = CLASS_CN.get(item["class_name"], "")
    return jsonify({"samples": manifest})


# ---------------------------------------------------------------- 推理接口


def _resolve_inputs():
    """从请求里取出待推理的阵列。

    返回 (arrays, labels, sources)；labels 为真实标签列表（可含 None）。
    """
    form = request.form
    manifest = {m["id"]: m for m in load_manifest()}

    ids = []
    if form.get("sample_ids"):
        ids = [s.strip() for s in form["sample_ids"].split(",") if s.strip()]
    elif form.get("sample_id"):
        ids = [form["sample_id"].strip()]

    arrays, labels, sources = [], [], []
    for sid in ids:
        if sid not in manifest:
            raise ValueError(f"未知样本: {sid}")
        sample = manifest[sid]
        array = np.load(os.path.join(SAMPLE_DIR, sample["file"]))
        arrays.append(array)
        labels.append(sample["class_name"])
        sources.append(sid)

    # 兼容两种字段名：单样本页前端发的是 file，批量/脚本发的是 files
    uploads = request.files.getlist("files") or request.files.getlist("file")
    for fs in uploads:
        if not fs or not fs.filename:
            continue
        arrays.append(read_upload(fs))
        labels.append(None)
        sources.append(fs.filename)

    if not arrays:
        raise ValueError("请上传 CSI 文件或选择示例样本")
    return arrays, labels, sources


def _model_from_request(default="lenet"):
    name = request.form.get("model", default)
    if name not in VALID_MODELS:
        raise ValueError("未知模型")
    return name


@app.route("/api/predict", methods=["POST"])
def api_predict():
    t_req = time.perf_counter()
    try:
        model_name = _model_from_request()
        arrays, labels, sources = _resolve_inputs()
        result = predict(arrays[0], model_name)
        result["true_label"] = labels[0]
        result["true_cn"] = CLASS_CN.get(labels[0], "") if labels[0] else ""
        result["source"] = sources[0]
        # v2：口径拆成两个——latency_ms 是纯前向，request_ms 是整个请求（含预处理与事件写盘）
        result["request_ms"] = round((time.perf_counter() - t_req) * 1000, 2)

        if result["is_fall"]:
            result["event"] = record_event(
                source=f"单样本 · {sources[0]}",
                model_name=model_name,
                predicted=result["predicted"],
                predicted_cn=result["predicted_cn"],
                confidence=result["confidence"],
            )
        return jsonify(result)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 400


@app.route("/api/compare", methods=["POST"])
def api_compare():
    """同一样本，两个模型各跑一遍，看差异。"""
    try:
        arrays, labels, sources = _resolve_inputs()
        out = {
            "source": sources[0],
            "true_label": labels[0],
            "true_cn": CLASS_CN.get(labels[0], "") if labels[0] else "",
            "results": {},
        }
        for name in VALID_MODELS:
            r = predict(arrays[0], name)
            r.pop("heatmap", None)  # 对比模式不重复传热力图
            out["results"][name] = r
        return jsonify(out)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 400


@app.route("/api/predict-batch", methods=["POST"])
def api_predict_batch():
    try:
        model_name = _model_from_request()
        arrays, labels, sources = _resolve_inputs()
        results, elapsed = predict_batch(arrays, model_name)

        rows = []
        correct = 0
        labeled = 0
        fall_total = 0
        fall_hit = 0
        for arr, label, src, r in zip(arrays, labels, sources, results):
            r.pop("heatmap", None)  # 批量结果不传热力图，减小体积
            is_correct = None
            if label is not None:
                labeled += 1
                is_correct = label == r["predicted"]
                correct += int(is_correct)
                if label == "fall":
                    fall_total += 1
                    fall_hit += int(r["is_fall"])
            rows.append(
                {
                    "source": src,
                    "true_label": label,
                    "true_cn": CLASS_CN.get(label, "") if label else "",
                    "predicted": r["predicted"],
                    "predicted_cn": r["predicted_cn"],
                    "confidence": r["confidence"],
                    "is_fall": r["is_fall"],
                    "is_correct": is_correct,
                }
            )
            if r["is_fall"]:
                record_event(
                    source=f"批量检测 · {src}",
                    model_name=model_name,
                    predicted=r["predicted"],
                    predicted_cn=r["predicted_cn"],
                    confidence=r["confidence"],
                )

        return jsonify(
            {
                "model": model_name,
                "rows": rows,
                "summary": {
                    "total": len(rows),
                    "labeled": labeled,
                    "correct": correct,
                    "accuracy": (correct / labeled) if labeled else None,
                    "fall_total": fall_total,
                    "fall_hit": fall_hit,
                    "fall_recall": (fall_hit / fall_total) if fall_total else None,
                    "elapsed_ms": round(elapsed, 1),
                },
            }
        )
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 400


def _json_body():
    data = request.get_json(silent=True) or {}
    form = request.form
    if not data and form:
        data = {k: form[k] for k in form}
    return data


def motion_energy(window: np.ndarray):
    """v3：用相邻帧幅度差的均值当运动能量代理，返回 (动作期能量, 后段能量)。

    window: (250, 90)。前 125 帧视为动作发生段，后 125 帧视为动作之后。

    实测结论（versions/_bench/gate.json）：UT-HAR 的 250 帧是"单个动作"的切片，
    前后两半都在动，七类的能量比全部落在 0.98~1.01，这个门控在该数据上不可用；
    它成立的前提是"跌倒之后一直躺着"的连续实采流。因此默认关闭，需显式传 gate=true。
    """
    d = np.abs(np.diff(np.asarray(window, dtype=np.float32), axis=0)).mean(axis=1)
    head = float(d[:125].mean()) + 1e-6
    tail = float(d[125:].mean())
    return head, tail


@app.route("/api/stream", methods=["POST"])
def api_stream():
    """连续滑窗监测：把多个样本首尾拼成一条连续信号流，按步长滑窗推理。

    判定逻辑：连续 K 个窗口都判为跌倒（且跌倒概率 ≥ 阈值）才触发告警。
    v3 新增可选的"跌倒后静止"门控：传 gate=true 时，还要求该窗口后段运动能量
    相对动作期衰减到 ratio_gate 以下，否则只记录不告警（需实采连续流才有效）。
    """
    try:
        data = _json_body()
        model_name = data.get("model", "lenet")
        if model_name not in VALID_MODELS:
            return jsonify({"error": "未知模型"}), 400

        stride = max(5, min(125, int(data.get("stride", 25))))
        k = max(1, min(8, int(data.get("k", 3))))
        threshold = float(data.get("threshold", config.FALL_THRESHOLD))

        ids = data.get("sample_ids") or []
        if isinstance(ids, str):
            ids = [s.strip() for s in ids.split(",") if s.strip()]
        manifest = {m["id"]: m for m in load_manifest()}
        if not ids:
            # v2：不再默认塞一条跌倒样本。v1 的默认值会让任何一次“直接点运行”
            # 都必然在第 9 窗报警，看起来像结果写死；这里改成显式提示。
            return jsonify({"error": "请先选择至少一段 CSI 片段再运行连续监测"}), 400

        segments = []
        ok_ids = []
        for sid in ids:
            if sid not in manifest:
                raise ValueError(f"未知样本: {sid}")
            sample = manifest[sid]
            arr = np.load(os.path.join(SAMPLE_DIR, sample["file"]))
            arr = np.asarray(arr, dtype=np.float32).reshape(250, 90)
            segments.append(arr)
            ok_ids.append({"id": sid, "class_name": sample["class_name"],
                           "cn": CLASS_CN.get(sample["class_name"], "")})

        signal = np.concatenate(segments, axis=0)  # (N*250, 90)
        total = signal.shape[0]

        windows, starts = [], []
        for start in range(0, total - 250 + 1, stride):
            windows.append(signal[start:start + 250])
            starts.append(start)

        results, elapsed = predict_batch(windows, model_name)

        frames = []
        hits = 0
        alert_idx = None
        ratio_gate = float(data.get("energy_ratio", config.ENERGY_DROP_RATIO))
        use_gate = bool(data.get("gate", False))  # 默认关闭，见 motion_energy 的实测说明
        for i, (start, r) in enumerate(zip(starts, results)):
            hit = r["is_fall"] and r["fall_prob"] >= threshold
            hits = hits + 1 if hit else 0
            head, tail = motion_energy(windows[i])
            energy_ratio = tail / head
            # v3：静止门控只在显式开启时参与判定，其余情况仅作为观测字段返回
            quiet = energy_ratio <= ratio_gate
            item = {
                "index": i,
                "start": start,
                "end": start + 250,
                "predicted": r["predicted"],
                "predicted_cn": r["predicted_cn"],
                "confidence": r["confidence"],
                "fall_prob": r["fall_prob"],
                "is_fall": r["is_fall"],
                "hit": hit,
                "quiet": bool(quiet),
                "energy_ratio": round(float(energy_ratio), 3),
                "streak": hits,
            }
            frames.append(item)
            if alert_idx is None and hits >= k and (quiet or not use_gate):
                alert_idx = i

        alert = None
        if alert_idx is not None:
            alert = {
                "window_index": alert_idx,
                "at_frame": frames[alert_idx]["end"],
                "predicted": frames[alert_idx]["predicted"],
                "predicted_cn": frames[alert_idx]["predicted_cn"],
                "confidence": frames[alert_idx]["confidence"],
                "streak": frames[alert_idx]["streak"],
            }
            alert["event"] = record_event(
                source=f"连续监测 · {alert_idx + 1}/{len(frames)} 窗触发",
                model_name=model_name,
                predicted=alert["predicted"],
                predicted_cn=alert["predicted_cn"],
                confidence=alert["confidence"],
                detail=f"连续 {alert['streak']} 窗判为跌倒，阈值 {threshold:.2f}",
            )

        return jsonify(
            {
                "model": model_name,
                "segments": ok_ids,
                "total_frames": int(total),
                "stride": stride,
                "k": k,
                "threshold": threshold,
                "windows": frames,
                "alert": alert,
                "elapsed_ms": round(elapsed, 1),
            }
        )
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 400


# ---------------------------------------------------------------- 事件接口


@app.route("/api/events")
def api_events():
    events = _load_events()
    pending = sum(1 for e in events if e.get("status") == "待处置")
    return jsonify({"events": events, "total": len(events), "pending": pending})


@app.route("/api/events/<eid>/ack", methods=["POST"])
def api_event_ack(eid):
    with _lock:
        events = _load_events()
        for e in events:
            if e["id"] == eid:
                e["status"] = "已处置"
                e["acked_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                _save_events(events)
                return jsonify({"ok": True, "event": e})
    return jsonify({"error": "事件不存在"}), 404


@app.route("/api/events/clear", methods=["POST"])
def api_event_clear():
    with _lock:
        _save_events([])
    return jsonify({"ok": True})


@app.route("/api/events/export")
def api_event_export():
    events = _load_events()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["时间", "来源", "模型", "预测动作", "置信度", "说明", "状态", "处置时间"])
    for e in events:
        writer.writerow(
            [
                e.get("time", ""),
                e.get("source", ""),
                e.get("model_display", e.get("model", "")),
                e.get("predicted_cn") or e.get("predicted", ""),
                e.get("confidence", ""),
                e.get("detail", ""),
                e.get("status", ""),
                e.get("acked_at", ""),
            ]
        )
    data = "\ufeff" + buf.getvalue()
    return Response(
        data,
        mimetype="text/csv; charset=utf-8",
        headers={"Content-Disposition": "attachment; filename=fall_events.csv"},
    )


# ---------------------------------------------------------------- v4 无线 / 接入 / 房间 / 安全


def _sample_array(sid: str) -> np.ndarray:
    manifest = {m["id"]: m for m in load_manifest()}
    if sid not in manifest:
        raise ValueError(f"未知样本: {sid}")
    arr = np.load(os.path.join(SAMPLE_DIR, manifest[sid]["file"]))
    return np.asarray(arr, dtype=np.float32).reshape(250, 90)


def _norm_amp(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32).reshape(250, 90)
    dmin, dmax = arr.min(), arr.max()
    return (arr - dmin) / (dmax - dmin + 1e-8)


def _partial_amp(arr: np.ndarray, progress: float) -> np.ndarray:
    """只保留动作前 progress 的帧，尾部用最后一帧补齐（"事情才发生到一半"）。"""
    amp = _norm_amp(arr)
    k = max(2, min(250, int(round(250 * float(progress)))))
    head = amp[:k]
    pad = np.repeat(head[-1:], 250 - k, axis=0)
    return np.concatenate([head, pad], axis=0)


@torch.no_grad()
def _probs_of(amp: np.ndarray, model_name: str) -> np.ndarray:
    model = get_model(model_name)
    logits = model(_amp_to_tensor(amp).to(_device))
    return torch.softmax(logits, dim=1)[0].cpu().numpy()


@app.route("/api/wireless")
def api_wireless():
    """无线链路配置 + 当前数据源状态，页面顶部与答辩口径共用同一份。"""
    return jsonify({
        "wireless": config.WIRELESS,
        "channels": list(config.CHANNELS),
        "input_shape": list(config.INPUT_SHAPE),
        "sources": [
            {"id": "udp", "name": "CSITool UDP", "port": config.UDP_PORT,
             "ready": True, "hint": "Intel 5300 / Atheros 网卡发 UDP，tools/csi_live.py --mode udp"},
            {"id": "http", "name": "路由器 HTTP", "ready": True,
             "hint": "网关 GET /csi 返回 {\"amp\":[...90]}，tools/csi_live.py --mode http"},
            {"id": "replay", "name": "样本回放", "ready": True,
             "hint": "无硬件时验证整条链路，tools/csi_live.py --mode replay"},
            {"id": "sample", "name": "页面示例样本", "ready": True, "hint": "直接点选，不占端口"},
        ],
        "live": {
            "mode": "live" if _live["updated"] and time.time() - _live["updated"] < 5 else "sample",
            "source": _live["source"],
            "frames": len(_live["frames"]),
            "updated": _live["updated"],
        },
        "ingest": {"endpoint": "/api/ingest", "auth": "X-API-Key"},
    })


@app.route("/api/ingest", methods=["POST"])
def api_ingest():
    """实体设备/采集端把 250 帧推进来的入口。

    鉴权：请求头 X-API-Key（默认 csi-demo-key，启动时可用 CSI_API_KEY 覆盖）。
    载荷：{"source":"udp","frames":[[90 个数] × N]}；也接受 {"amp": ...}。
    """
    key = request.headers.get("X-API-Key") or (request.get_json(silent=True) or {}).get("key")
    if key != config.INGEST_API_KEY:
        return jsonify({"error": "API Key 无效", "hint": "请求头需带 X-API-Key"}), 401
    data = request.get_json(silent=True) or {}
    frames = data.get("frames") or data.get("amp") or []
    if not frames:
        return jsonify({"error": "frames 为空"}), 400
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != 90:
        return jsonify({"error": f"每帧应为 90 个值，实际 {arr.shape[1]}"}), 400

    with _live_lock:
        _live["frames"] = arr[-250:].tolist()
        _live["source"] = data.get("source", "unnamed")
        _live["device"] = data.get("device", "")
        _live["updated"] = round(time.time(), 3)
        n = len(_live["frames"])
        ready = n >= 250

    out = {"ok": True, "frames": n, "window_ready": ready,
           "source": _live["source"], "received_at": time.strftime("%H:%M:%S")}
    if not ready:
        return jsonify(out)

    amp = np.asarray(_live["frames"], dtype=np.float32)
    fp = _registry.check(amp) if _registry.feat_mean is not None else None
    if fp and fp["verdict"] in ("replay", "forged"):
        out["security"] = fp
        out["blocked"] = True
        out["prediction"] = None
        return jsonify(out)

    r = predict(amp, "mobilelite")
    r.pop("heatmap", None)
    out["prediction"] = {
        "predicted": r["predicted"], "predicted_cn": r["predicted_cn"],
        "confidence": round(r["confidence"], 4), "fall_prob": round(r["fall_prob"], 4),
        "is_fall": r["is_fall"],
    }
    out["latency_ms"] = round(r["latency_ms"], 2)
    if fp:
        out["security"] = fp
    with _live_lock:
        _live["prediction"] = out["prediction"]
        _live["history"] = (_live["history"] + [out["prediction"]])[-40:]
        _live["fall_streak"] = _live["fall_streak"] + 1 if r["is_fall"] else 0
        streak = _live["fall_streak"]
    if r["is_fall"] and streak == 2:
        # 只在"刚跨过连续 2 窗"这一步记一条，之后持续躺地不重复刷屏；
        # 起来（出现非跌倒窗口，streak 归零）后再跌才会重新报。
        ev = record_event(source=f"实时接入 · {_live['source']}", model_name="mobilelite",
                          predicted=r["predicted"], predicted_cn=r["predicted_cn"],
                          confidence=r["confidence"],
                          detail=f"连续 {streak} 个实时窗口判为跌倒，来源 {_live['source']}")
        out["event"] = ev
    return jsonify(out)


@app.route("/api/live")
def api_live():
    with _live_lock:
        return jsonify({
            "frames": len(_live["frames"]),
            "source": _live["source"],
            "device": _live["device"],
            "updated": _live["updated"],
            "ago_s": round(time.time() - _live["updated"], 1) if _live["updated"] else None,
            "prediction": _live["prediction"],
            "history": _live["history"][-12:],
            "fall_streak": _live["fall_streak"],
            "mode": "live" if _live["updated"] and time.time() - _live["updated"] < 5 else "idle",
        })


@app.route("/api/live/reset", methods=["POST"])
def api_live_reset():
    with _live_lock:
        _live.update({"frames": [], "source": None, "device": None, "updated": 0.0,
                      "prediction": None, "history": [], "fall_streak": 0})
    return jsonify({"ok": True})


@app.route("/api/room/step", methods=["POST"])
def api_room_step():
    """房间场景推进一步：给一部分观测，返回当前动作 + 下一步动作概率 + 风险等级。

    下一步概率 = 模型当前动作后验 × 场景转移先验（矩阵乘），两个来源分开返回，
    页面上把"模型 70% / 先验 30%"写清楚，避免看起来像拍脑袋。
    """
    try:
        data = _json_body()
        sid = data.get("sample_id")
        progress = float(data.get("progress", 0.6))
        model_name = data.get("model") or "mobilelite"
        if model_name not in VALID_MODELS:
            model_name = "mobilelite"
        arr = _sample_array(sid)
        amp = _partial_amp(arr, progress)
        t0 = time.perf_counter()
        p_cur = _probs_of(amp, model_name)

        # 先验矩阵：行=当前动作，列=下一步动作
        prior = np.zeros((config.NUM_CLASSES, config.NUM_CLASSES), dtype=np.float64)
        for i, cur in enumerate(config.UT_HAR_CLASSES):
            row = NEXT_PRIOR.get(cur, {})
            v = np.array([row.get(nxt, 1e-6) for nxt in config.UT_HAR_CLASSES])
            prior[i] = v / v.sum()
        p_next = p_cur.astype(np.float64) @ prior
        p_next = p_next / p_next.sum()

        cur_idx = int(p_cur.argmax())
        nxt_idx = int(p_next.argmax())
        fall_i = config.FALL_LABEL
        # 风险 = 当前窗判跌倒的概率 + 下一窗被预测跌倒的概率（各占 0.6 / 0.4）。
        # 为什么不给"当前概率"叠两次权重：实测（8 段剧本 × 6 个观测进度）那样会把
        # 走路的一次误判抬到 0.8 以上、当场误报警；改成两窗加权后，跌倒段 0.59–0.70，
        # 其余动作全部 ≤0.35，阈值 0.5 只对跌倒段生效。
        risk = float(min(1.0, 0.6 * float(p_cur[fall_i]) + 0.4 * float(p_next[fall_i])))
        level = "high" if risk >= 0.5 else ("watch" if risk >= 0.28 else "calm")
        # 真正触发告警要三个条件同时成立（页面连 2 窗才算数），防止单窗误判就拉响
        suggest_alert = bool(risk >= 0.5 and p_cur[fall_i] >= 0.6 and p_next[fall_i] >= 0.35)
        order = np.argsort(-p_next)[:3]
        return jsonify({
            "sample_id": sid,
            "true_label": next((m["class_name"] for m in load_manifest() if m["id"] == sid), None),
            "progress": round(progress, 3),
            "model": model_name,
            "current": {
                "class": config.UT_HAR_CLASSES[cur_idx],
                "cn": CLASS_CN.get(config.UT_HAR_CLASSES[cur_idx], ""),
                "confidence": round(float(p_cur[cur_idx]), 4),
                "probs": [round(float(v), 4) for v in p_cur],
            },
            "next": {
                "class": config.UT_HAR_CLASSES[nxt_idx],
                "cn": CLASS_CN.get(config.UT_HAR_CLASSES[nxt_idx], ""),
                "prob": round(float(p_next[nxt_idx]), 4),
                "fall_prob": round(float(p_next[fall_i]), 4),
                "top3": [{"class": config.UT_HAR_CLASSES[k], "cn": CLASS_CN.get(config.UT_HAR_CLASSES[k], ""),
                          "prob": round(float(p_next[k]), 4)} for k in order],
            },
            "risk": round(risk, 3),
            "level": level,
            "suggest_alert": suggest_alert,
            "gate": {"p_cur_fall": round(float(p_cur[fall_i]), 4),
                     "p_next_fall": round(float(p_next[fall_i]), 4),
                     "need": "risk≥0.5 且 当前跌倒≥0.6 且 下窗跌倒≥0.35"},
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
            "obs_seconds": round(250 * progress / config.WIRELESS["packet_rate_hz"], 3),
        })
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 400


@app.route("/api/room/alert", methods=["POST"])
def api_room_alert():
    """房间场景确认告警：写事件 + 下发设备，返回逐设备送达结果。"""
    try:
        data = _json_body()
        sid = data.get("sample_id", "")
        risk = float(data.get("risk", 0))
        event = record_event(
            source=f"房间场景 · {sid}",
            model_name=data.get("model", "mobilelite"),
            predicted="fall",
            predicted_cn="跌倒",
            confidence=float(data.get("confidence", risk)),
            detail=f"下一步跌倒风险 {risk:.2f}，连续两窗超阈值后触发",
        )
        return jsonify({"event": event, "deliveries": event.get("deliveries", [])})
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 400


@app.route("/api/security/status")
def api_security_status():
    return jsonify({
        "registered": _registry.feat_mean is not None,
        "registered_windows": len(_registry.feats),
        "registered_at": _security_meta["registered_at"],
        "threshold": round(_registry.threshold, 3) if _registry.threshold else None,
        "link_name": _registry.name,
        "attacks": _security_meta["attacks"][-8:],
    })


@app.route("/api/security/register", methods=["POST"])
def api_security_register():
    """用一批"确认是本人、本人房间"的窗口注册信道指纹。"""
    try:
        data = _json_body()
        # 重新注册 = 换一条链路/换一个房间，先把旧登记清掉，否则窗口会越攒越多
        _registry.feats.clear()
        _registry.windows.clear()
        # 每个动作各取一个窗口注册（7 个），既能覆盖动作多样性，又留出别的窗口做"正常放行"演示
        ids = data.get("sample_ids") or ["lie_down_0", "fall_1", "pickup_0", "run_1",
                                         "sit_down_0", "stand_up_1", "walk_0"]
        amps = [_norm_amp(_sample_array(s)) for s in ids]
        n = _registry.add(amps)
        _security_meta["registered_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _security_meta["registered_windows"] = n
        return jsonify({"ok": True, "windows": n, "ids": ids,
                        "threshold": round(_registry.threshold, 3),
                        "registered_at": _security_meta["registered_at"]})
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 400


@app.route("/api/security/check", methods=["POST"])
def api_security_check():
    """检查一段 CSI 是不是来自登记的链路（重放 / 伪造 / 正常）。"""
    try:
        data = _json_body()
        mode = data.get("mode", "genuine")
        sid = data.get("sample_id", "walk_0")
        arr = _sample_array(sid)
        amp = _norm_amp(arr)
        if mode == "replay":
            amp = _norm_amp(_sample_array("walk_0"))  # 直接播注册过的窗口
        elif mode == "forged":
            # 伪造注入：攻击者拿不到你的信道结构，只能合成一段"像 CSI"的数据灌进来。
            # 这里叠一层高斯扰动模拟合成注入——真实 CSI 的幅度是平滑的，人为叠加会在
            # 时间维留下粗糙度（d1 抬高），这正是 tamper_score 的判据。
            rng = np.random.default_rng(7)
            base = _norm_amp(_sample_array(sid))
            amp = np.clip(base + 0.06 * rng.normal(size=base.shape), 0, 1)
        elif mode == "fgsm":
            eps = float(data.get("eps", 0.02))
            model = get_model(data.get("model", "mobilelite"))
            adv = security.attack_once(model, amp, eps=eps, steps=1)["adv_amp"]
            amp = _norm_amp(np.asarray(adv, dtype=np.float32))
        out = _registry.check(amp)
        out["mode"] = mode
        return jsonify(out)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 400


@app.route("/api/security/attack", methods=["POST"])
def api_security_attack():
    """对抗扰动攻击 + 两种防御的实测结果。"""
    try:
        data = _json_body()
        sid = data.get("sample_id", "fall_0")
        model_name = data.get("model", "fusion")
        eps = float(data.get("eps", 0.02))
        steps = int(data.get("steps", 8))
        arr = _norm_amp(_sample_array(sid))
        model = get_model(model_name)

        t0 = time.perf_counter()
        res = security.attack_once(model, arr, eps=eps, steps=steps)
        ms = (time.perf_counter() - t0) * 1000

        adv = np.asarray(res.pop("adv_amp"), dtype=np.float32)
        # 防御 1：时间平滑后再判
        sm = security.smooth_defense(adv, k=3)
        p_sm = _probs_of(sm, model_name)
        clean_p = _probs_of(arr, model_name)
        # 防御 2：时间维粗糙度检测（参考值取两个正常样本的 d1 中位数）
        ref_rough = float(np.median([security.channel_fingerprint(a)[-3]
                                     for a in [_norm_amp(_sample_array(s)) for s in ("walk_0", "sit_down_0")]]))
        tamper = security.tamper_score(adv, ref_rough)

        _security_meta["attacks"].append({
            "at": time.strftime("%H:%M:%S"), "sample": sid, "eps": eps,
            "success": res["success"], "clean": res["clean_pred"], "adv": res["adv_pred"],
        })
        return jsonify({
            "sample_id": sid,
            "model": model_name,
            "eps": eps,
            "steps": steps,
            "attack": res,
            "linf": res["linf"],
            "defense": {
                "smooth_pred": config.UT_HAR_CLASSES[int(p_sm.argmax())],
                "smooth_conf": round(float(p_sm.max()), 4),
                "smooth_recovered": bool(int(p_sm.argmax()) == int(clean_p.argmax())),
                "tamper": tamper,
            },
            "latency_ms": round(ms, 1),
            "adv_amp_preview": adv[::5, ::3].round(3).tolist(),
        })
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 400


@app.route("/api/devices")
def api_devices():
    return jsonify({"devices": notify.load_devices(), "log": notify.recent_log(20)})


@app.route("/api/devices/test", methods=["POST"])
def api_devices_test():
    """发一条测试告警，验证设备链路是否通。"""
    fake = {"id": "test", "time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "predicted_cn": "跌倒（测试）", "confidence": 0.99,
            "source": "设备联调测试", "room": "客厅"}
    return jsonify({"deliveries": notify.dispatch(fake)})


@app.route("/api/devices/log")
def api_devices_log():
    return jsonify({"log": notify.recent_log(50)})


if __name__ == "__main__":
    print(f"设备: {_device} | 样本数: {len(load_manifest())} | 指标: {os.path.exists(METRICS_PATH)}")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
