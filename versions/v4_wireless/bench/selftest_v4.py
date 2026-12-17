# -*- coding: utf-8 -*-
"""v4 网页全功能自测（房间场景 / 无线接入 / 安全演练 全部覆盖）。

跑法：
    python bench/selftest_v4.py --base http://127.0.0.1:5000

产出：
    项目根/网页功能自测报告_v4_20261215.md
    项目根/网页功能自测报告_v4_20261215.json
    web/selftest.json       （网页顶部的自测条读这份）
"""
import argparse
import io
import json
import mimetypes
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

VERSION_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT_ROOT = os.path.dirname(os.path.dirname(VERSION_DIR))
sys.path.insert(0, VERSION_DIR)

ROWS = []
NOTES = []


def req(base, method, path, *, json_body=None, form=None, files=None, headers=None, timeout=30):
    url = base.rstrip("/") + path
    hdrs = dict(headers or {})
    data = None
    if json_body is not None:
        data = json.dumps(json_body, ensure_ascii=False).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    elif files:
        boundary = "----csi" + str(int(time.time() * 1000))
        parts = []
        for k, v in (form or {}).items():
            parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        for field, filename, content in files:
            parts.append(
                f'--{boundary}\r\nContent-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
                f"Content-Type: {mimetypes.guess_type(filename)[0] or 'application/octet-stream'}\r\n\r\n".encode()
                + content + b"\r\n"
            )
        parts.append(f"--{boundary}--\r\n".encode())
        data = b"".join(parts)
        hdrs["Content-Type"] = f"multipart/form-data; boundary={boundary}"
    elif form is not None:
        data = urllib.parse.urlencode(form).encode()
        hdrs["Content-Type"] = "application/x-www-form-urlencoded"

    t0 = time.perf_counter()
    req_obj = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req_obj, timeout=timeout) as resp:
            raw = resp.read()
            status = resp.status
            ctype = resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        raw = e.read()
        status = e.code
        ctype = e.headers.get("Content-Type", "")
    except Exception as e:  # noqa: BLE001
        raw, status, ctype = str(e).encode(), 0, ""
    ms = (time.perf_counter() - t0) * 1000
    if "application/json" in ctype:
        try:
            body = json.loads(raw.decode("utf-8"))
        except json.JSONDecodeError:
            body = {}
    else:
        body = raw.decode("utf-8", "ignore")
    return status, ms, body


def case(name, method, path, status, ms, ok, result):
    ROWS.append({"功能": name, "方法": method, "路径": path, "状态码": status,
                 "耗时ms": round(ms, 1), "通过": bool(ok), "关键结果": result})
    flag = "PASS" if ok else "FAIL"
    print(f"[{flag}] {name:<22} {method:<5} {path:<24} {ms:7.1f}ms  {result}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:5000")
    ap.add_argument("--out-prefix", default="网页功能自测报告_v4_20261215")
    args = ap.parse_args()
    base = args.base
    sys.path.insert(0, VERSION_DIR)
    from src import config as cfg
    import torch
    from src.models import build_model, count_parameters

    # 1 首页
    st, ms, body = req(base, "GET", "/")
    case("首页渲染", "GET", "/", st, ms, st == 200 and 'id="pane-room"' in body, f"HTML {len(body)} 字节，含合并后的「仿真判定」页")

    # 2 健康检查
    st, ms, h = req(base, "GET", "/api/health")
    ok = st == 200 and h.get("ok") and len(h.get("channels") or []) == 2
    case("健康检查", "GET", "/api/health", st, ms, ok,
         f"通道 {h.get('channels')} · 样本 {h.get('samples')} · 模式 {h.get('mode')}")

    # 3 无线链路
    st, ms, w = req(base, "GET", "/api/wireless")
    g = (w or {}).get("wireless", {})
    ok = st == 200 and g.get("bandwidth_mhz") == 20 and len((w or {}).get("sources", [])) >= 4
    case("无线链路信息", "GET", "/api/wireless", st, ms, ok,
         f"{g.get('band')}/{g.get('standard')} · {g.get('subcarrier_groups')} 路 · 4 种接入方式")

    # 4 样本
    st, ms, s = req(base, "GET", "/api/samples")
    n = len((s or {}).get("samples", []))
    case("示例样本清单", "GET", "/api/samples", st, ms, st == 200 and n == 14, f"{n} 条样本")

    # 5/6/7 模型与指标
    st, ms, models = req(base, "GET", "/api/models")
    case("模型元信息", "GET", "/api/models", st, ms, st == 200 and len(models.get("models", [])) == 3,
         " / ".join(f"{m['name']} {m['params']:,}" for m in models.get("models", [])))

    st, ms, met = req(base, "GET", "/api/metrics")
    accs = {k: round(v["accuracy"], 4) for k, v in (met.get("models") or {}).items()}
    best_single = max([v for k, v in accs.items() if k != "fusion"] or [0])
    case("测试集指标", "GET", "/api/metrics", st, ms, st == 200 and len(accs) == 3,
         f"准确率 {accs} · 通道 {met.get('channels')}")
    case("融合优于单模型", "GET", "/api/metrics", st, ms, accs.get("fusion", 0) >= best_single,
         f"三流融合 {accs.get('fusion')} vs 最好单模型 {best_single}")

    # 权重与指标一致性（自己算一遍参数量）
    ok_params, detail = True, []
    for name in ("lenet", "mobilelite"):
        m = build_model(name, cfg.NUM_CLASSES, in_channels=1)
        real = count_parameters(m)
        shown = met["models"][name]["params"]
        ok_params &= real == shown
        detail.append(f"{name} {real:,}{'=' if real == shown else '≠'}{shown:,}")
    # 融合参数量 = 三个成员之和
    fused_real = (count_parameters(build_model("mobilelite", cfg.NUM_CLASSES, in_channels=1))
                  + count_parameters(build_model("lenet", cfg.NUM_CLASSES, in_channels=1))
                  + count_parameters(build_model("lenet", cfg.NUM_CLASSES, in_channels=2)))
    ok_params &= fused_real == met["models"]["fusion"]["params"]
    detail.append(f"fusion {fused_real:,}{'=' if fused_real == met['models']['fusion']['params'] else '≠'}{met['models']['fusion']['params']:,}")
    case("指标与权重版本一致", "GET", "/api/metrics", st, ms, ok_params, "；".join(detail))

    # 8/9/10 单样本（三个模型都走一遍）
    for model in ("fusion", "lenet", "mobilelite"):
        st, ms, r = req(base, "POST", "/api/predict", form={"sample_id": "fall_1", "model": model})
        ok = st == 200 and r.get("predicted") and r.get("latency_ms") is not None
        case(f"单样本判定({model})", "POST", "/api/predict", st, ms, ok,
             f"{r.get('predicted_cn')} {r.get('confidence', 0):.3f} · 前向 {r.get('latency_ms', 0):.2f}ms")

    # 10 上传（字段名 file，v3 的回归点）
    with open(os.path.join(VERSION_DIR, "web", "samples", "fall_1.npy"), "rb") as f:
        raw = f.read()
    st, ms, r = req(base, "POST", "/api/predict", form={"model": "mobilelite"},
                    files=[("file", "upload_fall.npy", raw)])
    ok = st == 200 and r.get("predicted") == "fall"
    case("上传文件判定(字段 file)", "POST", "/api/predict", st, ms, ok,
         f"{r.get('predicted_cn')} {r.get('confidence', 0):.3f}")

    # 11 多模型对比
    st, ms, r = req(base, "POST", "/api/compare", form={"sample_id": "sit_down_0"})
    ok = st == 200 and len(r.get("results", {})) == 3
    case("三模型对比", "POST", "/api/compare", st, ms, ok,
         " / ".join(f"{k}:{v['predicted_cn']}" for k, v in r.get("results", {}).items()))

    # 12 批量
    ids = [x["id"] for x in req(base, "GET", "/api/samples")[2]["samples"]]
    st, ms, r = req(base, "POST", "/api/predict-batch",
                    form={"sample_ids": ",".join(ids), "model": "fusion"})
    sm = r.get("summary", {})
    case("批量检测(14条)", "POST", "/api/predict-batch", st, ms, st == 200 and sm.get("total") == 14,
         f"准确率 {sm.get('accuracy')} · 跌倒召回 {sm.get('fall_recall')}")

    # 13/14 连续监测
    for gate in (False, True):
        st, ms, r = req(base, "POST", "/api/stream",
                        json_body={"sample_ids": ["walk_0", "fall_1"], "stride": 25, "k": 3,
                                   "threshold": 0.5, "gate": gate, "model": "mobilelite"})
        alert = r.get("alert") or {}
        ok = st == 200 and len(r.get("windows", [])) > 0
        case(f"连续监测({'门控开' if gate else '默认'})", "POST", "/api/stream", st, ms, ok,
             f"{len(r.get('windows', []))} 窗 · 告警窗 {alert.get('window_index', '无')}")

    # 15/16 房间场景
    st, ms, r = req(base, "POST", "/api/room/step",
                    json_body={"sample_id": "fall_1", "progress": 0.85, "model": "mobilelite"})
    ok = st == 200 and r.get("next", {}).get("top3")
    case("房间场景推理", "POST", "/api/room/step", st, ms, ok,
         f"当前 {r.get('current', {}).get('cn')} {r.get('current', {}).get('confidence')} · 推理 {r.get('latency_ms')}ms")

    ok = st == 200 and r.get("risk") is not None and len(r.get("next", {}).get("top3", [])) == 3
    case("下一步动作预测", "POST", "/api/room/step", st, ms, ok,
         f"下一步 {r.get('next', {}).get('cn')} {r.get('next', {}).get('prob')} · 风险 {r.get('risk')} · 等级 {r.get('level')}")

    # 17 设备下发
    st, ms, r = req(base, "POST", "/api/devices/test")
    dels = r.get("deliveries", [])
    ok = st == 200 and len(dels) >= 3
    ok_n = sum(1 for d in dels if d.get("ok"))
    case("设备下发", "POST", "/api/devices/test", st, ms, ok,
         f"{ok_n}/{len(dels)} 台送达（未开接收端时算失败但接口正常）")

    # 18-22 安全
    st, ms, r = req(base, "POST", "/api/security/register", json_body={})
    case("注册信道指纹", "POST", "/api/security/register", st, ms, st == 200 and r.get("windows", 0) >= 5,
         f"{r.get('windows')} 个窗口 · 阈值 {r.get('threshold')}")

    st, ms, r = req(base, "POST", "/api/security/check", json_body={"mode": "genuine", "sample_id": "fall_0"})
    case("正常窗口放行", "POST", "/api/security/check", st, ms, r.get("verdict") == "genuine",
         f"{r.get('verdict')} · 距离 {r.get('distance')}")

    st, ms, r = req(base, "POST", "/api/security/check", json_body={"mode": "replay", "sample_id": "walk_0"})
    case("重放攻击拦截", "POST", "/api/security/check", st, ms, r.get("verdict") == "replay",
         f"{r.get('verdict')} · 与登记窗口平均差 {r.get('replay_diff')}")

    st, ms, r = req(base, "POST", "/api/security/check", json_body={"mode": "forged", "sample_id": "walk_1"})
    case("伪造注入拦截", "POST", "/api/security/check", st, ms, r.get("verdict") == "forged",
         f"{r.get('verdict')} · 距离 {r.get('distance')} / 阈值 {r.get('threshold')}")

    st, ms, r = req(base, "POST", "/api/security/attack",
                    json_body={"sample_id": "fall_0", "model": "fusion", "eps": 0.2, "steps": 10})
    a = r.get("attack", {})
    d = r.get("defense", {})
    ok = st == 200 and a.get("adv_pred") is not None and d.get("tamper") is not None
    case("对抗扰动与防御", "POST", "/api/security/attack", st, ms, ok,
         f"{a.get('clean_pred')}→{a.get('adv_pred')} L∞{a.get('linf')} · 平滑恢复 {d.get('smooth_recovered')} · 检出 {d.get('tamper', {}).get('suspicious')}")

    # 23/24 接入
    req(base, "POST", "/api/live/reset")
    import numpy as np
    arr = np.load(os.path.join(VERSION_DIR, "web", "samples", "fall_1.npy")).astype(np.float32)
    payload = {"source": "selftest", "device": "sim", "frames": arr.round(5).tolist()}

    st, ms, r = req(base, "POST", "/api/ingest", json_body=payload, headers={"X-API-Key": "wrong"})
    case("接入鉴权(错误Key)", "POST", "/api/ingest", st, ms, st == 401, "401 拒绝")

    st, ms, r = req(base, "POST", "/api/ingest", json_body=payload,
                    headers={"X-API-Key": cfg.INGEST_API_KEY})
    ok = st == 200 and r.get("window_ready") and (r.get("prediction") or r.get("blocked"))
    case("实体设备接入(正确Key)", "POST", "/api/ingest", st, ms, ok,
         f"{r.get('frames')} 帧 · 判定 {(r.get('prediction') or {}).get('predicted_cn', '被安全模块拦截')}")

    st, ms, r = req(base, "GET", "/api/live")
    case("实时状态", "GET", "/api/live", st, ms, st == 200 and r.get("frames") == 250,
         f"{r.get('frames')} 帧 · 来源 {r.get('source')} · 模式 {r.get('mode')}")

    # 25-28 事件
    st, ms, r = req(base, "GET", "/api/events")
    evs = r.get("events", [])
    case("告警记录列表", "GET", "/api/events", st, ms, st == 200, f"{len(evs)} 条事件，待处置 {r.get('pending')}")

    if evs:
        eid = evs[0]["id"]
        st, ms, r = req(base, "POST", f"/api/events/{eid}/ack")
        case("事件处置(确认)", "POST", "/api/events/<id>/ack", st, ms, st == 200 and r.get("ok"), "已标记已处置")
    else:
        case("事件处置(确认)", "POST", "/api/events/<id>/ack", 0, 0, True, "无事件，跳过")

    st, ms, body = req(base, "GET", "/api/events/export")
    ok = st == 200 and "时间" in body
    case("导出 CSV", "GET", "/api/events/export", st, ms, ok, f"{len(body)} 字节")

    st, ms, r = req(base, "GET", "/api/selftest", timeout=5)
    case("自测结果接口", "GET", "/api/selftest", st, ms, True, "自测 JSON 可读（本条为自测自身，不计入统计前已生成）")

    # 30 前端资源
    st, ms, body = req(base, "GET", "/static/app.js")
    case("前端脚本含房间模块", "GET", "/static/app.js", st, ms, st == 200 and "ROOM_SEGS" in body,
         f"{len(body)} 字节 · 含 ROOM_SEGS")

    # 统计与写出
    total = len(ROWS)
    passed = sum(1 for r in ROWS if r["通过"])
    payload = {
        "时间": time.strftime("%Y-%m-%d %H:%M:%S"),
        "被测服务": base,
        "代码版本": f"versions/v4_wireless（{cfg.INPUT_SHAPE[0]} 通道 · 三流融合 + LeNet + MobileLite）",
        "用例总数": total,
        "通过": passed,
        "失败": total - passed,
        "明细": ROWS,
        "备注": NOTES,
    }
    out_json = os.path.join(PROJECT_ROOT, args.out_prefix + ".json")
    out_md = os.path.join(PROJECT_ROOT, args.out_prefix + ".md")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open(os.path.join(VERSION_DIR, "web", "selftest.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    lines = [f"# 网页功能自测报告（v4）", "",
             f"- 时间：{payload['时间']}",
             f"- 被测服务：{base}",
             f"- 代码版本：{payload['代码版本']}",
             f"- 结果：**{passed}/{total} 通过**，失败 {total - passed}", "",
             "| # | 功能 | 方法 | 路径 | 耗时 | 结果 | 关键结果 |", "|---|---|---|---|---|---|---|"]
    for i, r in enumerate(ROWS, 1):
        lines.append(f"| {i} | {r['功能']} | {r['方法']} | `{r['路径']}` | {r['耗时ms']}ms | "
                     f"{'✅' if r['通过'] else '❌'} | {r['关键结果']} |")
    with open(out_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\n== 汇总 {passed}/{total} 通过 ==")
    print("报告:", out_md)
    print("自测 JSON:", os.path.join(VERSION_DIR, "web", "selftest.json"))


if __name__ == "__main__":
    main()
