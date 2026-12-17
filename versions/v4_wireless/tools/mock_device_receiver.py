# -*- coding: utf-8 -*-
"""本地设备接收端：模拟护士站大屏 / 家属推送网关 / 走廊灯控。

跑起来之后，网页上的告警下发会真的 POST 到这三个地址，返回 200 并打印收到的内容。
端口 5055，路径：
    /hook/nurse   护士站大屏
    /hook/family  家属手机网关
    /hook/light   走廊灯控

用法：
    python tools/mock_device_receiver.py
"""
import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "web", "devices_received.jsonl")

NAMES = {"/hook/nurse": "护士站大屏", "/hook/family": "家属手机", "/hook/light": "走廊灯控"}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(n).decode("utf-8", "ignore")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = {"raw": raw}
        name = NAMES.get(self.path, self.path)
        line = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "device": name,
                "path": self.path, "payload": data}
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        print(f"[{name}] 收到告警：{data.get('text')} / {data.get('predicted_cn')} "
              f"({data.get('confidence')}) @ {data.get('time')}")
        body = json.dumps({"ok": True, "device": name}, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print("设备接收端已启动：http://127.0.0.1:5055/hook/{nurse|family|light}")
    HTTPServer(("127.0.0.1", 5055), Handler).serve_forever()
