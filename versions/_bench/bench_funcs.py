# -*- coding: utf-8 -*-
"""功能与延迟回归：事件库坏文件、连续流默认参数、热力图尺寸、请求级延迟。
用法：PYTHONPATH=<代码根> python bench_funcs.py <版本名> <输出json>
"""
import json
import os
import sys
import tempfile
import time

import numpy as np

import web.app as A


def _run_event_case(raw, label):
    tmpdir = tempfile.mkdtemp(prefix="evt_")
    A.EVENTS_PATH = os.path.join(tmpdir, "events.json")
    with open(A.EVENTS_PATH, "w", encoding="utf-8") as f:
        f.write(raw)
    try:
        A.record_event(source="test", model_name="lenet", predicted="fall",
                       predicted_cn="跌倒", confidence=0.99, detail="回归测试")
    except Exception as e:  # noqa: BLE001
        return {"case": label, "error": f"{type(e).__name__}: {e}"}
    with open(A.EVENTS_PATH, encoding="utf-8") as f:
        now = json.load(f)
    backups = [n for n in os.listdir(tmpdir) if ".corrupt-" in n]
    backup_ok = False
    if backups:
        try:
            with open(os.path.join(tmpdir, backups[0]), encoding="utf-8") as f:
                json.load(f)
            backup_ok = True
        except Exception:  # noqa: BLE001
            backup_ok = False
    return {
        "case": label,
        "events_after": len(now),
        "backup_written": bool(backups),
        "backup_parseable": backup_ok,
        "original_bytes_kept": bool(backups),
    }


def test_corrupt_events():
    """两种坏文件：截断的 JSON、结构不对的合法 JSON。"""
    return {
        "truncated": _run_event_case('{"broken": ', "截断JSON"),
        "wrong_type": _run_event_case(json.dumps({"events": [{"id": "old1"}]}, ensure_ascii=False), "对象而非数组"),
    }


def test_stream_default():
    client = A.app.test_client()
    r = client.post("/api/stream", json={"model": "lenet"})
    body = r.get_json(silent=True) or {}
    return {
        "status": r.status_code,
        "has_error": "error" in body,
        "error": body.get("error", ""),
    }


def test_heatmap():
    arr = np.load(os.path.join(A.SAMPLE_DIR, "fall_0.npy"))
    res = A.predict(arr, "lenet")
    hm = np.array(res["heatmap"])
    return {"shape": list(hm.shape), "dtype": str(hm.dtype),
            "vmin": round(float(hm.min()), 4), "vmax": round(float(hm.max()), 4)}


def test_cold_start():
    """清空模型缓存后测第一个请求：页面显示的 latency_ms 是否会含冷启动开销。"""
    arr = np.load(os.path.join(A.SAMPLE_DIR, "fall_0.npy"))
    A._models.clear()
    t0 = time.perf_counter()
    first = A.predict(arr, "lenet")
    cold_wall = round((time.perf_counter() - t0) * 1000, 2)
    steady = []
    for _ in range(5):
        t0 = time.perf_counter()
        r = A.predict(arr, "lenet")
        steady.append(round((time.perf_counter() - t0) * 1000, 2))
    return {
        "cold_request_wall_ms": cold_wall,
        "cold_reported_latency_ms": round(first["latency_ms"], 2),
        "steady_p50_ms": sorted(steady)[len(steady) // 2],
        "steady_all_ms": steady,
        "reported_last_ms": round(r["latency_ms"], 2),
    }


def main():
    tag = sys.argv[1]
    out_path = sys.argv[2]
    res = {"version": tag, "root": A.config.ROOT_DIR}
    for name, fn in (("corrupt_events", test_corrupt_events),
                     ("stream_default", test_stream_default),
                     ("heatmap", test_heatmap),
                     ("cold_start", test_cold_start)):
        try:
            res[name] = fn()
        except Exception as e:  # noqa: BLE001
            res[name] = {"error": f"{type(e).__name__}: {e}"}
        print(name, "->", json.dumps(res[name], ensure_ascii=False))
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("saved", out_path)


if __name__ == "__main__":
    main()
