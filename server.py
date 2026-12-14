#!/usr/bin/env python3
"""
Agentic Support Assistant · 极简纯标准库 HTTP 服务端（零第三方依赖）
启动方式：python3 server.py（默认 http://127.0.0.1:8080，可用 PORT 环境变量修改）
"""
from __future__ import annotations

import binascii
import json
import os
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import agentic_search

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
KB_PATH = ROOT / "data" / "kb.json"
CHANNELS_DIR = ROOT / "data" / "channels"


def load_kb() -> dict:
    if KB_PATH.exists():
        return json.loads(KB_PATH.read_text(encoding="utf-8"))
    return {"chunks": [], "faq_cards": []}


def load_channels() -> dict[str, dict]:
    out: dict[str, dict] = {}
    if CHANNELS_DIR.exists():
        for p in sorted(CHANNELS_DIR.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                out[str(d.get("id") or p.stem)] = d
            except Exception as exc:
                print(f"[channel] 加载失败 {p.name}: {exc}", flush=True)
    return out


_data_lock = threading.Lock()
_cached_fp = ""
_KB_DATA: dict = {"chunks": [], "faq_cards": []}
_CHANNELS: dict[str, dict] = {}


def get_kb_and_channels() -> tuple[dict, dict[str, dict]]:
    """按文件指纹自动热重载知识库与渠道差异配置（修改 JSON 后无需重启服务）。"""
    global _cached_fp, _KB_DATA, _CHANNELS
    fp = agentic_search._kb_fingerprint()
    with _data_lock:
        if fp != _cached_fp:
            _KB_DATA = load_kb()
            _CHANNELS = load_channels()
            _cached_fp = fp
        return _KB_DATA, _CHANNELS


get_kb_and_channels()


class SupportHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        print(f"[http] {self.address_string()} - {fmt % args}", flush=True)

    def _send_json(self, status: HTTPStatus, data: dict | list) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        length = min(int(self.headers.get("Content-Length", "0") or 0), 128 * 1024)
        raw = self.rfile.read(length) if length > 0 else b"{}"
        try:
            obj = json.loads(raw.decode("utf-8"))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/health":
            kb_data, channels = get_kb_and_channels()
            self._send_json(HTTPStatus.OK, {
                "app": "online",
                "kbChunks": len(kb_data.get("chunks") or []),
                "faqCards": len(kb_data.get("faq_cards") or []),
                "channels": len(channels),
                **agentic_search.health_summary(),
            })
            return
        if path == "/api/channels":
            _, channels = get_kb_and_channels()
            items = [{"id": "default", "name": "通用官方渠道（基础政策）"}]
            for cid, c in channels.items():
                items.append({"id": cid, "name": c.get("name", cid)})
            self._send_json(HTTPStatus.OK, items)
            return
        if path in ("/", "/index.html"):
            html = (WEB_DIR / "index.html").read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not Found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        payload = self._read_json()

        if path == "/api/ask":
            question = str(payload.get("question") or "").strip()
            if not question or len(question) > 2000:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "问题为空或超过 2000 字"})
                return
            kb_data, channels = get_kb_and_channels()
            history = payload.get("history") if isinstance(payload.get("history"), list) else []
            cid = str(payload.get("channel") or "default").strip()
            channel = channels.get(cid) if cid != "default" else None

            try:
                res = agentic_search.run_agentic_search(
                    question, history, kb_data, channel=channel
                )
                rid = binascii.hexlify(os.urandom(6)).decode()
                cache_key = res.pop("_cacheKey", "")
                if cache_key:
                    agentic_search.bind_record_cache(rid, cache_key)
                res["recordId"] = rid
                self._send_json(HTTPStatus.OK, res)
            except Exception as exc:
                hits = agentic_search.retrieve_chunks(question, kb_data.get("chunks") or [], top_k=3)
                self._send_json(HTTPStatus.OK, {
                    "answer": f"模型暂未就绪（{exc}）。\n\n以下为本地关键词检索到的相关政策原文供参考；配置 llm_config.json（或设置 LLM_BASE_URL / LLM_MODEL 环境变量）后即可启用完整 Agentic Search 自主查证。",
                    "sources": [
                        {"id": h["id"], "documentTitle": h["documentTitle"], "article": h["article"], "text": h["text"]}
                        for h in hits
                    ],
                    "mode": "本地检索兜底",
                    "elapsed": 0.01,
                    "agentTrace": [],
                    "fallback": True,
                })
            return

        if path == "/api/review":
            rid = str(payload.get("recordId") or "")
            cleared = agentic_search.invalidate_by_record(rid)
            self._send_json(HTTPStatus.OK, {"ok": True, "cacheCleared": cleared})
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not Found"})


def main() -> None:
    port = int(os.environ.get("PORT", "8080"))
    host = os.environ.get("HOST", "127.0.0.1")
    srv = ThreadingHTTPServer((host, port), SupportHandler)
    kb_data, channels = get_kb_and_channels()
    print(f"Agentic Support Assistant 已启动：http://{host}:{port}", flush=True)
    print(f"知识库：{len(kb_data.get('chunks') or [])} 条政策 | {len(kb_data.get('faq_cards') or [])} 张规则卡 | {len(channels)} 个差异渠道", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
