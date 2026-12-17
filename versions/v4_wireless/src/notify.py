# -*- coding: utf-8 -*-
"""v4 告警下发：把跌倒预警真的发到"设备"上。

设备清单在 web/devices.json，字段：
    id / name / kind(http|mqtt) / url 或 broker+topic / enabled / timeout_ms

发送结果统一返回：device、ok、status、ms、error。失败不抛异常，
因为告警链路本身不该把主流程拖垮，只记录失败原因供页面展示。

mqtt 用最小的 3.1.1 客户端（CONNECT + PUBLISH QoS0 + DISCONNECT），
不依赖 paho，方便在被控网络环境里跑。
"""
import json
import os
import socket
import struct
import time
import urllib.error
import urllib.request

WEB_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "web")
DEVICES_PATH = os.path.join(WEB_DIR, "devices.json")
LOG_PATH = os.path.join(WEB_DIR, "devices_log.jsonl")


def load_devices():
    if not os.path.exists(DEVICES_PATH):
        return []
    with open(DEVICES_PATH, encoding="utf-8") as f:
        return json.load(f).get("devices", [])


def _log(entry: dict):
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        # 只留最近 300 行，避免文件无限长
        with open(LOG_PATH, "r", encoding="utf-8") as f:
            lines = f.readlines()[-300:]
        with open(LOG_PATH, "w", encoding="utf-8") as f:
            f.writelines(lines)
    except OSError:
        pass


def _http_post(url: str, payload: dict, timeout: float = 1.5):
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read(200).decode("utf-8", "ignore")
        return resp.status, body, (time.perf_counter() - t0) * 1000


def _mqtt_publish(host: str, port: int, topic: str, message: str, timeout: float = 1.5):
    """最小 MQTT 发布：CONNECT → PUBLISH(QoS0) → DISCONNECT。"""
    client_id = f"csi-web-{int(time.time())}".encode()
    vh = b"\x00\x04MQTT\x04\x02\x00\x3c"  # 协议名 MQTT / 4 / clean session / keepalive 60
    payload = struct.pack("!H", len(client_id)) + client_id
    connect = b"\x10" + bytes([len(vh) + len(payload)]) + vh + payload

    t = topic.encode()
    m = message.encode()
    pub_body = struct.pack("!H", len(t)) + t + m
    publish = b"\x30" + bytes([len(pub_body)]) + pub_body

    t0 = time.perf_counter()
    with socket.create_connection((host, port), timeout=timeout) as s:
        s.sendall(connect)
        s.recv(4)  # CONNACK
        s.sendall(publish)
        s.sendall(b"\xe0\x00")  # DISCONNECT
    return 0, "published", (time.perf_counter() - t0) * 1000


def dispatch(event: dict, devices=None, only_enabled: bool = True):
    """把一条告警分发给所有设备，返回逐设备结果。"""
    devices = load_devices() if devices is None else devices
    payload = {
        "type": "fall_alert",
        "text": "检测到跌倒风险",
        "event_id": event.get("id"),
        "time": event.get("time"),
        "predicted_cn": event.get("predicted_cn") or event.get("predicted"),
        "confidence": event.get("confidence"),
        "source": event.get("source"),
        "room": event.get("room", "客厅"),
        "action_hint": "请立即确认老人状态",
    }
    results = []
    for dev in devices:
        if only_enabled and not dev.get("enabled", True):
            results.append({"device": dev.get("name"), "id": dev.get("id"), "kind": dev.get("kind"),
                            "ok": False, "status": "disabled", "ms": 0, "error": "设备未启用"})
            continue
        kind = dev.get("kind", "http")
        timeout = float(dev.get("timeout_ms", 1500)) / 1000
        try:
            if kind == "http":
                status, body, ms = _http_post(dev["url"], payload, timeout)
                ok = 200 <= int(status) < 300
                entry = {"device": dev.get("name"), "id": dev.get("id"), "kind": kind,
                         "ok": ok, "status": int(status), "ms": round(ms, 1),
                         "error": "" if ok else body[:120]}
            elif kind == "mqtt":
                _, status, ms = _mqtt_publish(dev["broker"], int(dev.get("port", 1883)),
                                              dev["topic"], json.dumps(payload, ensure_ascii=False), timeout)
                entry = {"device": dev.get("name"), "id": dev.get("id"), "kind": kind,
                         "ok": True, "status": status, "ms": round(ms, 1), "error": ""}
            else:
                entry = {"device": dev.get("name"), "id": dev.get("id"), "kind": kind,
                         "ok": False, "status": "unsupported", "ms": 0, "error": "未知通道"}
        except urllib.error.URLError as e:
            entry = {"device": dev.get("name"), "id": dev.get("id"), "kind": kind,
                     "ok": False, "status": "unreachable", "ms": 0, "error": str(e.reason)[:120]}
        except Exception as e:  # noqa: BLE001
            entry = {"device": dev.get("name"), "id": dev.get("id"), "kind": kind,
                     "ok": False, "status": "error", "ms": 0, "error": str(e)[:120]}
        entry["at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        entry["event_id"] = payload["event_id"]
        _log(entry)
        results.append(entry)
    return results


def recent_log(limit: int = 30):
    if not os.path.exists(LOG_PATH):
        return []
    with open(LOG_PATH, encoding="utf-8") as f:
        lines = [l for l in f if l.strip()]
    out = []
    for line in reversed(lines[-limit:]):
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out
