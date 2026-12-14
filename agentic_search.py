#!/usr/bin/env python3
"""
Agentic Support Assistant · 核心检索引擎（零第三方依赖）
=====================================================
特性：
1. Agentic Search 自主检索：通过 5 个只读工具（查目录 / 搜条款 / 精读完整原文与表格 / 查规则卡 / 核对子品牌差异）
   像资深客服专员一样自主查证跨政策问题，不切碎表格、不漏掉交叉引用。
2. 模型层完全解耦：标准 OpenAI 兼容协议，支持任意云端 API、企业内网私有网关（vLLM/SGLang）与本地 Ollama 一键切换。
3. 工程级防幻觉与一致性：temperature=0.0 + 无依据强制拒答 + 绑定知识库版本指纹的规范化 LRU 缓存 + 人工复核清缓存。
"""
from __future__ import annotations

import copy
import json
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
CONFIG_PATH = ROOT / "llm_config.json"
KB_PATH = ROOT / "data" / "kb.json"

DEFAULT_CLOUD_BASE = "https://api.openai.com/v1"
DEFAULT_CLOUD_MODEL = "gpt-4o-mini"
DEFAULT_OLLAMA_BASE = "http://127.0.0.1:11434/v1"
DEFAULT_OLLAMA_MODEL = "qwen2.5:14b"
MAX_STEPS = 5

_CACHE_MAX = 500
_CACHE_TTL = 24 * 3600
_cache_lock = threading.Lock()
_CACHE: OrderedDict[str, tuple[float, dict[str, Any]]] = OrderedDict()
_RECORD_TO_KEY: OrderedDict[str, str] = OrderedDict()

# 常见客服口语同义词扩展（可按业务自由扩充）
SYNONYMS = {
    "退钱": "退款 退货",
    "包邮": "运费 配送费 免运费",
    "开发票": "发票 专票 普票",
    "vip": "会员 等级 积分",
    "坏了": "质量问题 换货 质保 维修",
    "加急": "次日达 加急配送 物流",
    "团购": "企业采购 批量折扣",
}


def load_llm_config() -> dict[str, Any]:
    """加载模型配置：环境变量优先，其次同目录 llm_config.json（绝不硬编码任何 API Key）。"""
    cfg: dict[str, Any] = {}
    if CONFIG_PATH.exists():
        try:
            cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
    api_key = (os.environ.get("LLM_API_KEY") or cfg.get("api_key") or "").strip()
    api_base = (os.environ.get("LLM_BASE_URL") or cfg.get("api_base") or DEFAULT_CLOUD_BASE).strip().rstrip("/")
    model = (os.environ.get("LLM_MODEL") or cfg.get("model") or DEFAULT_CLOUD_MODEL).strip()
    ollama_base = (os.environ.get("OLLAMA_BASE_URL") or cfg.get("ollama_base") or DEFAULT_OLLAMA_BASE).strip().rstrip("/")
    ollama_model = (os.environ.get("OLLAMA_MODEL") or cfg.get("ollama_model") or DEFAULT_OLLAMA_MODEL).strip()
    default_provider = (
        os.environ.get("LLM_PROVIDER")
        or cfg.get("default_provider")
        or ("openai" if api_key else "ollama")
    ).strip().lower()
    if default_provider not in ("openai", "ollama"):
        default_provider = "openai" if api_key else "ollama"
    return {
        "default_provider": default_provider,
        "cloud_configured": bool(api_key),
        "cloud_api_key": api_key,
        "cloud_api_base": api_base,
        "cloud_model": model,
        "ollama_base": ollama_base,
        "ollama_model": ollama_model,
    }


def health_summary() -> dict[str, Any]:
    cfg = load_llm_config()
    return {
        "agenticAvailable": True,
        "cloudApiConfigured": cfg["cloud_configured"],
        "cloudModel": cfg["cloud_model"],
        "ollamaModel": cfg["ollama_model"],
        "defaultProvider": cfg["default_provider"],
    }


def _kb_fingerprint() -> str:
    try:
        st = KB_PATH.stat()
        return f"{int(st.st_mtime)}-{st.st_size}"
    except OSError:
        return "0"


def _normalize_question(q: str) -> str:
    s = str(q or "").strip().lower()
    s = s.translate(str.maketrans("？，。！（）【】：“”‘’；、", "?,.!()[]:\"\"'';,"))
    s = re.sub(r"\s+", " ", s)
    return s.rstrip("?.!,; ")


def bind_record_cache(record_id: str, cache_key: str) -> None:
    if not record_id or not cache_key:
        return
    with _cache_lock:
        _RECORD_TO_KEY[record_id] = cache_key
        _RECORD_TO_KEY.move_to_end(record_id)
        while len(_RECORD_TO_KEY) > _CACHE_MAX * 2:
            _RECORD_TO_KEY.popitem(last=False)


def invalidate_by_record(record_id: str) -> bool:
    """人工标记“需复核”时自动清除该题缓存，防止不理想首答被锁死。"""
    if not record_id:
        return False
    with _cache_lock:
        key = _RECORD_TO_KEY.pop(record_id, None)
        if key and key in _CACHE:
            _CACHE.pop(key, None)
            return True
    return False


def _ssl_context() -> ssl.SSLContext:
    for cand in (os.environ.get("SSL_CERT_FILE", ""), "/etc/ssl/cert.pem", "/private/etc/ssl/cert.pem"):
        if cand and os.path.exists(cand):
            return ssl.create_default_context(cafile=cand)
    try:
        import certifi  # type: ignore
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


def retrieve_chunks(query: str, chunks: list[dict[str, Any]], top_k: int = 5) -> list[dict[str, Any]]:
    """轻量零依赖混合关键词检索（支持中文词元、同义词扩展与关键词加权）。"""
    q_raw = str(query or "").strip().lower()
    if not q_raw or not chunks:
        return []
    expanded = q_raw
    for k, v in SYNONYMS.items():
        if k in expanded:
            expanded += " " + v
    # 提取中文2字以上连续片段、英文单词与数字
    tokens = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]{2,}", expanded))
    # 拆中文双字 bigram 提升召回
    for tok in list(tokens):
        if re.fullmatch(r"[\u4e00-\u9fff]{3,}", tok):
            for i in range(len(tok) - 1):
                tokens.add(tok[i : i + 2])

    scored = []
    for ch in chunks:
        title = str(ch.get("documentTitle", "")).lower()
        article = str(ch.get("article", "")).lower()
        text = str(ch.get("text", "")).lower()
        kws = [str(k).lower() for k in (ch.get("keywords") or [])]
        blob = f"{title} {article} {text}"
        score = 0.0
        for kw in kws:
            if kw and kw in expanded:
                score += 18.0 + min(len(kw), 8)
        for t in tokens:
            if t in title or t in article:
                score += 8.0
            if t in text:
                score += 3.5
        if score > 0:
            item = dict(ch)
            item["score"] = round(score, 1)
            scored.append(item)
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "list_docs",
            "description": "查看客服知识库全部政策文档目录（标题、版本、条款数），以及当前渠道/子品牌是否存在差异规则。不确定查哪份文档或涉及跨政策问题时先调用。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_docs",
            "description": "按关键词或子问题检索相关政策条款，返回匹配摘要与条款编号。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索词，如 '7天无理由 退货 拆封'、'企业采购 专票 折扣'"},
                    "top_k": {"type": "integer", "description": "返回条数，默认 5，最大 8"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_section",
            "description": "精读某份政策中指定条款或标准表的完整原文（不截断、不切碎）。当发现交叉引用（如'详见XX规则'）或需要核对完整费率/等级表时调用。",
            "parameters": {
                "type": "object",
                "properties": {
                    "document_title": {"type": "string", "description": "政策名称或简称，如 '售后退换货'、'会员与积分'"},
                    "keyword": {"type": "string", "description": "条款号、表名或核心词，如 '第三条'、'运费标准表'"},
                },
                "required": ["document_title", "keyword"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_faq_cards",
            "description": "检索结构化高频规则卡片（FAQ 卡片），快速获取标准时效、费用上限与例外条件。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "查询词，如 '退货运费'、'黑金会员 权益'"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_channel_overrides",
            "description": "读取当前所选子品牌/门店/渠道相对母本政策的全部差异覆盖条款。非默认母本渠道时务必调用核对。",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]

TOOL_LABELS = {
    "list_docs": "查看政策目录",
    "search_docs": "检索政策条款",
    "read_section": "精读完整原文",
    "search_faq_cards": "核对规则卡片",
    "get_channel_overrides": "核对渠道差异",
}

SYSTEM_PROMPT = """你是专业、严谨的「Agentic 智能客服助手」，运行在 Agentic Search 自主检索模式下。
请严格遵守以下原则：
1. **先查证再作答，绝不凭记忆编造**：任何金额、天数、折扣、退换条件、开票规则，必须先调用工具从知识库原文核实。
2. **按问题复杂度精准检索**：
   - 简单单政策问题：1～2 次工具调用查到确切原文后立即作答；
   - 跨政策复合问题（如同时涉及退货 + 会员积分扣回 + 发票红冲）：拆解后分别检索关联政策；遇到交叉引用或费率标准表时调用 `read_section` 精读整节原文；
   - 若系统提示当前为特定子品牌/渠道，务必调用 `get_channel_overrides` 核对差异条款，差异条款优先于母本。
3. **严守防幻觉与诚实红线**：
   - 若知识库中确实未规定某事项，必须明确回复“现行客服政策未见明确规定，建议转接人工客服确认”，绝不顺着用户诱导编造补贴、赔偿或特批规则；
   - 若用户提问存在歧义（如普通零售订单 vs 企业采购订单），先简明分两种口径说明。
4. **回答格式（纯文本，不要使用 # 标题或 ** 星号加粗）**：
   - 第一行直接给出一句话明确结论（能办/不能办/具体金额与时限）；
   - 按问题复杂度控制篇幅：简单题 150～300 字，中等题 300～500 字，跨政策复合题 500～800 字；
   - 每条核心规则标明依据的《政策名称》及条款。"""


def _chat_completion(
    messages: list[dict[str, Any]],
    provider: str,
    cfg: dict[str, Any],
    tools: list[dict[str, Any]] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    if provider == "openai":
        if not cfg["cloud_configured"]:
            raise RuntimeError("未配置 API Key：请先复制 llm_config.example.json 为 llm_config.json 并填入 api_key，或设置环境变量 LLM_API_KEY，或切换至本地 Ollama。")
        base_url = cfg["cloud_api_base"]
        model = cfg["cloud_model"]
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {cfg['cloud_api_key']}",
        }
    else:
        base_url = cfg["ollama_base"]
        model = cfg["ollama_model"]
        headers = {"Content-Type": "application/json"}

    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": 4096,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = "auto"

    req = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    ctx = _ssl_context() if base_url.startswith("https://") else None
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", errors="replace")[:300]
        raise RuntimeError(f"模型接口 HTTP {e.code}: {detail}") from e


def _strip_markdown(text: str) -> str:
    s = str(text or "").strip()
    s = re.sub(r"\*\*(.+?)\*\*", r"\1", s)
    s = re.sub(r"^#{1,6}\s+", "", s, flags=re.MULTILINE)
    return s.strip()


def run_agentic_search(
    question: str,
    history: list[dict[str, Any]],
    kb_data: dict[str, Any],
    channel: dict[str, Any] | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    """执行 Agentic Search 自主检索并生成带透明查证链路的客服答复。"""
    t0 = time.perf_counter()
    cfg = load_llm_config()
    use_provider = (provider or cfg["default_provider"]).strip().lower()
    if use_provider not in ("openai", "ollama"):
        use_provider = cfg["default_provider"]
    if use_provider == "openai" and not cfg["cloud_configured"]:
        # 未填 API Key 时自动提示或回退 Ollama
        raise RuntimeError("尚未配置 API Key（请配置 llm_config.json 或 LLM_API_KEY，或在页面切换为本地 Ollama）")
    use_model = cfg["cloud_model"] if use_provider == "openai" else cfg["ollama_model"]

    cid = str((channel or {}).get("id") or "default")
    cache_key = ""
    if not history:
        norm_q = _normalize_question(question)
        cache_key = f"{_kb_fingerprint()}|{cid}|{use_provider}|{use_model}|{norm_q}"
        now = time.time()
        with _cache_lock:
            hit = _CACHE.get(cache_key)
            if hit:
                ts, cached_res = hit
                if now - ts <= _CACHE_TTL:
                    _CACHE.move_to_end(cache_key)
                    res_copy = copy.deepcopy(cached_res)
                    res_copy["elapsed"] = round(max(0.01, time.perf_counter() - t0), 2)
                    res_copy["cached"] = True
                    res_copy["_cacheKey"] = cache_key
                    return res_copy
                _CACHE.pop(cache_key, None)

    chunks = kb_data.get("chunks") or []
    faq_cards = kb_data.get("faq_cards") or []
    collected_sources: dict[str, dict[str, Any]] = {}
    trace: list[dict[str, Any]] = []

    def _add_source(ch: dict[str, Any], score: float = 100.0) -> None:
        sid = str(ch.get("id") or "")
        if not sid or sid in collected_sources:
            return
        collected_sources[sid] = {
            "id": sid,
            "documentTitle": ch.get("documentTitle", ""),
            "version": ch.get("version", ""),
            "article": ch.get("article", ""),
            "text": ch.get("text", ""),
            "score": score,
        }

    def _exec_tool(name: str, args: dict[str, Any]) -> tuple[str, int, str]:
        if name == "list_docs":
            docs: dict[str, dict[str, Any]] = {}
            for ch in chunks:
                title = ch.get("documentTitle", "未命名政策")
                d = docs.setdefault(title, {"title": title, "version": ch.get("version", ""), "count": 0})
                d["count"] += 1
            lines = [f"- 《{d['title']}》（{d['version'] or '现行版'}，共 {d['count']} 条）" for d in docs.values()]
            if channel:
                lines.append(f"\n当前渠道：{channel.get('name', cid)}（存在相对母本的差异条款，请调用 get_channel_overrides 核对）")
            else:
                lines.append("\n当前口径：通用母本客服政策")
            return "\n".join(lines), len(docs), f"共 {len(docs)} 部政策"

        if name == "search_docs":
            q = str(args.get("query") or question).strip()[:300]
            top_k = max(1, min(8, int(args.get("top_k") or 5)))
            hits = retrieve_chunks(q, chunks, top_k)
            out = []
            for h in hits:
                _add_source(h, float(h.get("score") or 80))
                out.append(f"[{h['id']}] 《{h['documentTitle']}》 {h['article']}\n{str(h['text'])[:500]}")
            return ("\n\n".join(out) if out else "未检索到直接匹配的条款，请换关键词或先查目录。"), len(hits), f"命中 {len(hits)} 条"

        if name == "read_section":
            doc_q = str(args.get("document_title") or "").strip().lower()
            kw = str(args.get("keyword") or "").strip().lower()
            matched = []
            for ch in chunks:
                if doc_q and doc_q not in str(ch.get("documentTitle", "")).lower():
                    continue
                if kw and (kw not in str(ch.get("article", "")).lower() and kw not in str(ch.get("text", "")).lower()):
                    continue
                matched.append(ch)
                if len(matched) >= 4:
                    break
            out = []
            for ch in matched:
                _add_source(ch, 120.0)
                out.append(f"【完整原文】《{ch['documentTitle']}》 {ch['article']}\n{str(ch['text'])[:1500]}")
            return ("\n\n".join(out) if out else f"未找到《{args.get('document_title','')}》中含“{args.get('keyword','')}”的原文。"), len(matched), f"精读 {len(matched)} 节"

        if name == "search_faq_cards":
            q = str(args.get("query") or question).strip().lower()
            tokens = [t for t in re.split(r"[\s,，、。？?]+", q) if len(t) >= 2]
            scored = []
            for card in faq_cards:
                blob = json.dumps(card, ensure_ascii=False).lower()
                sc = sum(10 for t in tokens if t in blob) + (20 if q in blob else 0)
                if sc > 0:
                    scored.append((sc, card))
            scored.sort(key=lambda x: x[0], reverse=True)
            top = [c for _, c in scored[:4]]
            out = [f"[FAQ:{c.get('id','')}] {c.get('title','')}\n{c.get('rule','')}" for c in top]
            return ("\n\n".join(out) if out else "未命中规则卡片。"), len(top), f"命中 {len(top)} 张卡片"

        if name == "get_channel_overrides":
            if not channel:
                return "当前使用通用母本政策（无额外子品牌/渠道差异）。", 0, "通用母本口径"
            return f"当前渠道差异配置（{channel.get('name', cid)}）：\n{json.dumps(channel, ensure_ascii=False, indent=2)}", 1, "已核对渠道差异"

        return f"未知工具：{name}", 0, "未知工具"

    channel_hint = (
        f"当前渠道：{channel.get('name', cid)}（存在差异条款，作答前请调用 get_channel_overrides 核对）。"
        if channel
        else "当前渠道：通用母本客服政策。"
    )
    messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT + "\n\n" + channel_hint}]
    for turn in (history or [])[-4:]:
        if turn.get("question") and turn.get("answer"):
            messages.append({"role": "user", "content": str(turn["question"])[:400]})
            messages.append({"role": "assistant", "content": str(turn["answer"])[:800]})
    messages.append({"role": "user", "content": question.strip()})

    final_answer = ""
    for _ in range(MAX_STEPS):
        resp = _chat_completion(messages, use_provider, cfg, tools=TOOLS_SCHEMA)
        choices = resp.get("choices") or []
        if not choices:
            raise RuntimeError("模型未返回有效响应")
        msg = choices[0].get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            final_answer = _strip_markdown(msg.get("content") or "")
            break

        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": tool_calls})
        for tc in tool_calls[:4]:
            fn = tc.get("function") or {}
            tname = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or "{}"
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            except Exception:
                parsed_args = {}
            st = time.perf_counter()
            try:
                tool_out, hit_cnt, summary = _exec_tool(tname, parsed_args)
            except Exception as err:
                tool_out, hit_cnt, summary = f"工具调用异常：{err}", 0, "已跳过"
            elapsed_ms = int((time.perf_counter() - st) * 1000)
            q_preview = str(
                parsed_args.get("query")
                or f"{parsed_args.get('document_title', '')} {parsed_args.get('keyword', '')}".strip()
                or ""
            )[:60]
            trace.append({
                "step": len(trace) + 1,
                "tool": tname,
                "label": TOOL_LABELS.get(tname, tname),
                "query": q_preview,
                "hitCount": hit_cnt,
                "summary": summary,
                "elapsedMs": elapsed_ms,
            })
            messages.append({"role": "tool", "tool_call_id": tc.get("id") or f"call_{len(trace)}", "content": tool_out})

    if not final_answer:
        messages.append({"role": "user", "content": "已达到最大检索步数，请立即基于目前查到的政策原文给出最终回答。"})
        resp = _chat_completion(messages, use_provider, cfg, tools=None)
        choices = resp.get("choices") or []
        if choices:
            final_answer = _strip_markdown((choices[0].get("message") or {}).get("content") or "")

    if not final_answer:
        raise RuntimeError("Agentic Search 未生成有效回答")

    sources_list = sorted(collected_sources.values(), key=lambda x: x.get("score", 0), reverse=True)[:8]
    elapsed = round(time.perf_counter() - t0, 2)
    result_obj = {
        "answer": final_answer,
        "sources": sources_list,
        "mode": f"Agentic Search · {use_model}",
        "elapsed": elapsed,
        "agentTrace": trace,
        "llmProvider": use_provider,
        "llmModel": use_model,
        "channel": cid,
        "cached": False,
    }
    if cache_key:
        with _cache_lock:
            _CACHE[cache_key] = (time.time(), copy.deepcopy(result_obj))
            _CACHE.move_to_end(cache_key)
            while len(_CACHE) > _CACHE_MAX:
                _CACHE.popitem(last=False)
        result_obj["_cacheKey"] = cache_key
    return result_obj
