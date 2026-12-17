# -*- coding: utf-8 -*-
"""12 个接口的冒烟测试，跑完输出每个接口的返回码与关键字段。"""
import json
import os
import sys

import web.app as A

client = A.app.test_client()
rows = []


def rec(name, r, keys):
    body = r.get_json(silent=True) or {}
    rows.append({"api": name, "status": r.status_code,
                 "keys": [k for k in keys if k in body],
                 "error": body.get("error", "")})
    return body


rec("GET /", client.get("/"), [])
rec("GET /api/health", client.get("/api/health"), ["ok", "device", "models", "samples", "uptime_s"])
rec("GET /api/models", client.get("/api/models"), ["models"])
rec("GET /api/metrics", client.get("/api/metrics"), ["models", "classes"])
samples = rec("GET /api/samples", client.get("/api/samples"), ["samples"])
sid = samples.get("samples", [{}])[0].get("id", "")
fall_id = next((s["id"] for s in samples.get("samples", []) if s["class_name"] == "fall"), sid)

r = rec("POST /api/predict", client.post("/api/predict", data={"sample_id": fall_id, "model": "lenet"}),
        ["predicted", "confidence", "scores", "heatmap", "latency_ms", "request_ms"])
rec("POST /api/compare", client.post("/api/compare", data={"sample_id": fall_id, "model": "lenet"}),
    ["results"])
rec("POST /api/predict-batch", client.post("/api/predict-batch",
    data={"sample_ids": ",".join(s["id"] for s in samples.get("samples", [])[:4]), "model": "mobilelite"}),
    ["results", "summary"])
rec("POST /api/stream", client.post("/api/stream", json={
    "model": "lenet", "sample_ids": [fall_id, fall_id, fall_id], "stride": 50, "k": 2, "threshold": 0.4}),
    ["windows", "alert", "elapsed_ms"])
ev = rec("GET /api/events", client.get("/api/events"), ["events", "total", "pending"])
if ev.get("events"):
    rec("POST /api/events/<id>/ack", client.post(f"/api/events/{ev['events'][0]['id']}/ack"), ["ok"])
rec("GET /api/events/export", client.get("/api/events/export"), [])
rec("POST /api/events/clear", client.post("/api/events/clear"), ["ok"])

for r in rows:
    print(f'{r["status"]:>3}  {r["api"]:<28} keys={",".join(r["keys"])} {r["error"]}')
bad = [r for r in rows if r["status"] >= 400 and r["api"] != "GET /api/events/export"]
print("FAILED:", len(bad))
