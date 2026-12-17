# -*- coding: utf-8 -*-
"""v3 接口冒烟：/api/stream 默认仍能告警，开 gate=true 后被静止门控拦下。"""
import json
import os
import sys

ROOT = os.environ["CSI_ROOT"]
os.environ["CSI_CKPT"] = os.path.join(ROOT, "versions", "v3_improved", "checkpoints")
sys.path.insert(0, os.path.join(ROOT, "versions", "v3_improved", "web"))
import app as A  # noqa: E402

c = A.app.test_client()
man = A.load_manifest()
falls = [m["id"] for m in man if m["class_name"] == "fall"][:2]
body = {"model": "mobilelite", "sample_ids": falls, "stride": 25, "k": 3}

r = c.post("/api/stream", json=body)
d = r.get_json()
print("默认模式:", r.status_code, "窗数", len(d.get("windows", [])),
      "告警", bool(d.get("alert")), "首窗能量比", d.get("windows", [{}])[0].get("energy_ratio"))

r2 = c.post("/api/stream", json=dict(body, gate=True))
d2 = r2.get_json()
print("gate=true:", r2.status_code, "告警", bool(d2.get("alert")),
      "quiet 命中数", sum(1 for w in d2.get("windows", []) if w["quiet"]))

print("capture:", c.get("/api/capture").get_json())
print("health ok:", c.get("/api/health").get_json()["ckpt"])
