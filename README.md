# Agentic Support Assistant

> **零第三方依赖、轻量生产级的 Agentic Search 智能客服助手架构**  
> 专为**高准确度、跨政策联动、多渠道/多子品牌差异口径**的客服与制度问答场景设计。

## 为什么用 Agentic Search，而不是传统切片 RAG？

| 维度 | 1.0 传统切片 RAG | 2.0 Agentic Search（本架构） |
|---|---|---|
| **检索方式** | 单次向量召回 Top-K 碎片 | 像资深客服翻档案：**查目录 → 搜条款 → 精读原文 → 核对差异** |
| **跨政策联动** | 问两三份政策只捞出一半，漏掉关联条件 | 看到“详见《XX规则》”自动发起下一轮追查，查齐再作答 |
| **标准/费率表** | 切小了表头断层，切大了召回不准 | 通过 `read_section` 整节、整表完整精读 |
| **多渠道/子品牌** | 30 个门店/渠道要建 30 套孤立向量库，极易串台 | **1 套母本知识库 + N 份轻量 JSON 差异配置**，零重切、不串台 |
| **幻觉与可解释性** | 黑盒作答，拿错片段也会一本正经胡说 | 全程展示 **Agentic Search 查证链路**，无依据强制拒答 |
| **一致性与成本** | 每次重复推理，同题回答易波动 | `temperature=0.0` + 绑定知识库版本的规范化 LRU 缓存（复问 0.01s 秒回） |

---

## 系统架构

```mermaid
flowchart LR
    U["用户提问"] --> C{"规范化缓存命中?"}
    C -- "是 (0.01s)" --> OUT["透明链路 + 原文依据输出"]
    C -- "否" --> AG["Agentic Search 引擎<br/>(OpenAI 兼容 API / 本地 Ollama)"]
    AG --> T1["list_docs<br/>查看政策目录"]
    AG --> T2["search_docs<br/>混合关键词检索"]
    AG --> T3["read_section<br/>整节/整表精读"]
    AG --> T4["search_faq_cards<br/>高频规则卡片"]
    AG --> T5["get_channel_overrides<br/>核对子品牌/渠道差异"]
    T1 & T2 & T3 & T4 & T5 --> AG
    AG --> OUT
    OUT --> R["人工标记需复核 → 自动清缓存"]
```

---

## 快速开始（3 步运行，零 `pip install`）

仅需 **Python 3.10+**，无需安装任何第三方依赖包。

### 1. 配置模型（二选一，项目内绝不含任何 API Key）

**方式 A：接入任意 OpenAI 兼容 API（OpenAI / DeepSeek / 通义千问 / 企业内网 vLLM 网关）**
```bash
cp llm_config.example.json llm_config.json
# 编辑 llm_config.json，填入你的 api_base、api_key、model
```
或直接通过环境变量注入：
```bash
export LLM_BASE_URL="https://api.openai.com/v1"
export LLM_API_KEY="your-api-key-here"
export LLM_MODEL="gpt-4o-mini"
```

**方式 B：纯本地离线运行（Ollama）**
```bash
ollama pull qwen2.5:14b   # 建议 14B 及以上支持稳定 Tool Calling 的模型
export LLM_PROVIDER="ollama"
export OLLAMA_MODEL="qwen2.5:14b"
```

### 2. 启动服务
```bash
python3 server.py
```
浏览器打开 **http://127.0.0.1:8080** 即可体验。

### 3. 运行内置评测集
```bash
python3 eval/run_eval.py
```

---

## 如何替换为你的业务知识库？
1. 编辑 `data/kb.json`：按相同 JSON 结构填入你们的客服政策、FAQ 与规则卡片（修改后缓存自动失效）。
2. 在 `data/channels/` 下新增 JSON 文件：填入各子品牌/门店/渠道的差异覆盖条款，前端下拉框自动加载，无需重新切片或重建索引。

## 目录结构
```text
├── agentic_search.py          # Agentic Search 核心引擎（5 大工具 + 缓存 + 模型解耦）
├── server.py                  # 纯 Python 标准库服务端（/api/ask, /api/health, /api/channels, /api/review）
├── web/index.html             # 单文件现代客服前端（查证链路可视化、渠道切换、模型切换）
├── data/
│   ├── kb.json                # 虚构通用客服政策示例（售后/会员/物流/企业采购）
│   └── channels/
│       └── enterprise_vip.json # 虚构子品牌差异配置示例
├── eval/
│   ├── sample_questions.json  # 跨政策 + 差异覆盖 + 防幻觉评测样本
│   └── run_eval.py            # 一键批量评测脚本
├── llm_config.example.json    # 模型配置模板（无 Key）
├── .gitignore                 # 自动忽略 llm_config.json / .env
└── LICENSE                    # MIT
```

## License
MIT
