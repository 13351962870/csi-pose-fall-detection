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
from src.models import build_model, count_parameters  # noqa: E402
from src.csi_capture import WINDOW as CSI_WINDOW, live_available  # noqa: E402

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLE_DIR = os.path.join(WEB_DIR, "samples")
# v2：权重跟随数据根（config.ROOT_DIR 支持 CSI_ROOT），版本目录不必再拷贝一份权重
# v3：支持 CSI_CKPT 指定权重目录，便于 v3 权重与 v2 隔离、A/B 演示互不影响
CKPT_DIR = os.environ.get("CSI_CKPT") or os.path.join(config.ROOT_DIR, "checkpoints")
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

VALID_MODELS = ("lenet", "mobilelite")
MODEL_DISPLAY = {"lenet": "LeNetCNN", "mobilelite": "MobileLiteCNN"}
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


def get_model(name: str):
    if name not in _models:
        model = build_model(name, config.NUM_CLASSES)
        ckpt = os.path.join(CKPT_DIR, f"{name}_uthar.pt")
        model.load_state_dict(torch.load(ckpt, map_location=_device))
        model.to(_device).eval()
        # v2：加载后先空跑三次，把算子选择和内存分配的一次性开销挪出计时区间，
        # 否则第一次请求的 latency_ms 会包含几百毫秒的冷启动（v1 的 10.7 ms 即受此影响）
        with torch.no_grad():
            dummy = torch.zeros(1, 1, 250, 90, dtype=torch.float32, device=_device)
            for _ in range(3):
                model(dummy)
        _models[name] = model
    return _models[name]


def load_manifest():
    with open(os.path.join(SAMPLE_DIR, "manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def load_metrics():
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, encoding="utf-8") as f:
            return json.load(f)
    return None


def preprocess(array: np.ndarray) -> torch.Tensor:
    """把单条原始 CSI 整理成模型输入 (1,1,250,90)。

    v2 说明：这里用的是**单条样本自己**的 min/max，和训练时 dataset.py 的
    “整个划分共用一组极值”不是同一口径。原因是网页上传的样本没有划分上下文，
    只能就地归一化；两边的差异在 README 的口径表里写清楚，不再让注释含糊。
    """
    array = np.asarray(array).astype(np.float32)
    if array.ndim == 3:
        array = array[0]
    if array.shape != (250, 90):
        array = array.reshape(250, 90)
    dmin, dmax = array.min(), array.max()
    array = (array - dmin) / (dmax - dmin + 1e-8)
    return torch.from_numpy(array).reshape(1, 1, 250, 90)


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
        name: os.path.exists(os.path.join(CKPT_DIR, f"{name}_uthar.pt")) for name in VALID_MODELS
    }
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


if __name__ == "__main__":
    print(f"设备: {_device} | 样本数: {len(load_manifest())} | 指标: {os.path.exists(METRICS_PATH)}")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
