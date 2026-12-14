#!/usr/bin/env python3
"""一键运行示例评测集（调用 http://127.0.0.1:8080/api/ask）。"""
import json
import pathlib
import time
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent
QS = json.loads((ROOT / "sample_questions.json").read_text(encoding="utf-8"))
API_URL = "http://127.0.0.1:8080/api/ask"

for item in QS:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        API_URL,
        data=json.dumps({
            "question": item["question"],
            "channel": item.get("channel", "default"),
            "history": [],
        }, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    res = json.loads(urllib.request.urlopen(req, timeout=90).read().decode("utf-8"))
    dt = round(time.perf_counter() - t0, 2)
    print(f"[{item['id']} | {item['type']}] mode={res.get('mode')} | {dt}s | steps={len(res.get('agentTrace') or [])} | sources={len(res.get('sources') or [])}")
    print("  结论:", (res.get("answer") or "").splitlines()[0][:120])
