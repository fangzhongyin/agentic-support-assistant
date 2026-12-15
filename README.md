# Agentic Support Assistant (ASA)

> **稳定、可控、零依赖**的 Agentic Search 智能客服与政策问答框架。
>
> 用 `List → Search → Read → Override → Answer` 的自主查证链路替代传统“一锤子切片 RAG”，
>
> 并在工程层内置 **多渠道差异覆盖 + 绑定知识库版本的规范化缓存 + 人工复核闭环**，实现严谨业务场景下的 **"查得全、答得稳、不串台"**。

---

## 缘起

在搭建企业级智能客服或内部制度问答助手时，最容易上手的 1.0 方案是**传统切片 RAG**——把政策文档切块、向量化、一次性召回 Top-K 片段喂给大模型。

但在真实业务落地中，严肃客服（如售后退款联动积分与发票、企业阶梯采购与账期、多子品牌差异政策）往往是**零容错**的，传统 RAG 很快会撞上三堵墙：

1. **单次静态召回会漏项**：一个问题同时涉及《退换货政策》《会员积分规则》《发票管理办法》三份文档，单次向量检索只捞出一半片段，模型就会自信地漏掉关键约束，甚至顺着用户提问脑补不存在的赔偿条款。
2. **标准表天然两难**：费率表、会员等级表、折扣阶梯表切小了表头与数字断层，切大了向量语义被稀释、召回不准。
3. **多渠道/多子品牌越推广越重**：如果业务拓展到 30 家门店、子品牌或大客户渠道，传统 RAG 要维护 30 套孤立知识库，改一条通用政策得重切 30 遍，混在一个库里又极易串台。

**Agentic Support Assistant (ASA)** 对上述问题给出了一套极简、零第三方依赖的工程化解法：不靠堆砌复杂框架，而是给大模型配齐 **5 个精准只读工具**，让它像资深客服专员翻档案一样——先看目录、再检索条款、遇到“详见另文”或标准表就精读整节原文、最后核对当前渠道的差异覆盖条款，并把每一步查证链路透明地展示给用户。

无论你是想快速搭建一套可落地的智能客服系统，还是在对比传统 RAG 与 Agentic Search 的工程边界，希望这套轻量架构都能为你提供直接可运行的参考。

---

## 目录

- [核心特性](#核心特性)
- [1. 快速开始](#1-快速开始)
- [2. 系统架构与设计对比](#2-系统架构与设计对比)
- [3. 配置入口](#3-配置入口)
- [4. 五大检索工具与多渠道差异机制](#4-五大检索工具与多渠道差异机制)
- [5. 可靠性、防幻觉与一致性设计](#5-可靠性防幻觉与一致性设计)
- [6. 目录结构](#6-目录结构)
- [7. 评测与验证](#7-评测与验证)
- [8. 扩展点](#8-扩展点)
- [9. 路线图](#9-路线图)
- [10. License](#10-license)

---

## 核心特性

| 特性 | 说明 |
|---|---|
| **Agentic Search 自主查证** | 5 个只读工具（查目录 / 搜条款 / 精读原文与整表 / 核对规则卡 / 查渠道差异），按问题复杂度 1～5 轮自主收敛 |
| **零第三方依赖** | 服务端与检索引擎 100% 基于 Python 3.10+ 标准库编写，无需 `pip install`，克隆即可一行启动 |
| **模型层完全解耦** | 标准 OpenAI 兼容协议，支持任意云端 API（OpenAI / DeepSeek / Qwen）、企业内网私有网关（vLLM/SGLang）与本地 Ollama 一键切换 |
| **多渠道基础库 + 差异覆盖** | 全业务只需维护 **1 套基础政策库 + N 份轻量 JSON 差异表**，新渠道秒级热加载，零重切、不串台 |
| **整表精读不切碎** | 通过 `read_section` 按政策名与章节号完整读取原文与标准表，彻底告别切片断层 |
| **防幻觉与显式拒答** | `temperature=0.0` + 强制条款溯源 + 知识库未规定事项坚决拒答并引导转人工 |
| **一致性规范化缓存** | 线程安全 LRU 缓存绑定「知识库文件指纹 + 渠道 ID + 模型 + 规范化问题」，同题复问 `0.01s` 一字不差秒回 |
| **执行透明化** | 前端实时展示可折叠的 **Agentic Search 查证链路**（每步调用工具、关键词、命中数与毫秒耗时） |
| **人工复核闭环** | 点击「标记需复核」自动清除对应问题缓存，防止不理想的首答被锁死 |
| **无 Key 优雅降级** | 未配置 API Key 或模型暂不可用时自动回退至本地关键词检索原文，保证服务不白屏、不崩溃 |

---

## 1. 快速开始

### 1.1 环境要求
- Python 3.10+（零第三方依赖，无需创建复杂虚拟环境）
- 任选其一模型后端：任意 OpenAI 兼容 API（需自备 Key），或本地 [Ollama](https://ollama.com)

### 1.2 配置模型（仓库内绝不含任何 API Key，不预设默认模型）

任意支持 OpenAI 兼容协议（`/v1/chat/completions` + Tool Calling）的服务均可直接接入，包括云端商业 API、企业内网 vLLM/SGLang 网关或本地 Ollama：

```bash
cp llm_config.example.json llm_config.json
# 编辑 llm_config.json，填入你自己的 api_base、api_key（免鉴权本地服务可留空）与 model
```

或直接通过环境变量注入（优先级高于配置文件）：
```bash
export LLM_BASE_URL="<你的 OpenAI 兼容接口地址>"
export LLM_API_KEY="<你的 API Key，本地免鉴权服务可留空>"
export LLM_MODEL="<你的模型名称>"
```

### 1.3 启动服务
```bash
python3 server.py
```
如需自定义监听地址与端口，可通过 `HOST` / `PORT` 环境变量指定。打开浏览器访问终端打印的地址即可体验内置的 4 道跨政策与防幻觉示例题。

---

## 2. 系统架构与设计对比

### 2.1 执行流水线

```mermaid
flowchart LR
    U["用户提问"] --> N["问题规范化<br/>(去空格/统一标点)"]
    N --> C{"LRU 缓存命中?<br/>(仅首轮 & 绑定 KB 指纹)"}
    C -- "命中 (0.01s)" --> OUT["透明链路 + 原文依据输出"]
    C -- "未命中" --> AG["Agentic Search 引擎<br/>(temperature=0.0, max_steps=5)"]
    AG --> T1["list_docs<br/>查看政策目录"]
    AG --> T2["search_docs<br/>同义词 + 关键词检索"]
    AG --> T3["read_section<br/>整节 / 整表精读"]
    AG --> T4["search_faq_cards<br/>高频规则卡片"]
    AG --> T5["get_channel_overrides<br/>核对子品牌/渠道差异"]
    T1 & T2 & T3 & T4 & T5 --> AG
    AG --> SAVE["写入版本化缓存"] --> OUT
    OUT --> R["人工点「需复核」→ 立即清缓存"]
```

### 2.2 为什么不用传统切片 RAG？

| 对比维度 | 1.0 传统切片 RAG | 2.0 Agentic Search（本框架） |
|---|---|---|
| **跨政策联动** | 一次性 Top-K 召回，容易只捞出第一份文档、漏掉关联约束 | 看到“详见《XX规则》”自动发起下一轮检索，跨多份文档查全 |
| **标准/费率表** | 切小了表头断层，切大了向量语义被稀释、召回不准 | `read_section` 完整读取整节原文与标准表，核算精准 |
| **幻觉控制** | 捞错片段会“一本正经胡说”，或被诱导提问带偏 | 比对多份政策适用边界，无依据强制拒答并转人工 |
| **多渠道推广** | N 个渠道/子品牌要维护 N 套孤立知识库，改通用规则要重切 N 遍 | **1 套基础库 + N 份 JSON 差异表**，基础政策一改全局同步、绝不串台 |

> **适用边界说明**：传统切片 RAG 在**单文档 FAQ、极速低成本检索**等容错率较高的场景依然非常实用；本架构主要针对**跨多份政策联动、长标准表核算、多租户差异覆盖**这类对准确度要求极高的复杂客服与合规问答场景。

### 2.3 一个直观的跨政策例子

> **用户提问**：*“我是黑金会员，买了一台智能手表拆封未激活，签收第 5 天想退货，运费和包装费怎么算？之前送的积分和开过的电子专票怎么处理？”*

- **传统 RAG**：往往只召回《售后退换货政策》第一条，漏掉黑金会员免首重退货运费、2 倍积分扣回折现规则以及已抵扣专票红冲流程。
- **Agentic Search**：
  1. `search_docs("智能手表 拆封 退货")` → 确认未激活拆封扣 30 元包装复原费；
  2. `read_section("会员等级与积分规则", "退货运费")` → 确认黑金会员免首重退货运费；
  3. `read_section("会员等级与积分规则", "积分扣回")` → 确认全额扣回含 2 倍积分，不足按 100 积分 = 1 元抵扣退款；
  4. `read_section("企业采购与发票管理办法", "红冲")` → 区分专票是否已抵扣给出对应红冲步骤。

---

## 3. 配置入口

所有模型配置遵循 **环境变量 > 本地 `llm_config.json`** 优先级，不预设任何具体模型名；`llm_config.json` 已列入 `.gitignore`，不会进入版本控制：

| 环境变量 | `llm_config.json` 字段 | 说明 |
|---|---|---|
| `LLM_BASE_URL` | `api_base` | 任意 OpenAI 兼容接口地址（云端 API / 内网网关 / 本地模型服务） |
| `LLM_API_KEY` | `api_key` | API 密钥（**切勿提交到仓库**；本地免鉴权模型可留空） |
| `LLM_MODEL` | `model` | 实际调用的模型名称（需支持 Function Calling / Tool Use） |

---

## 4. 五大检索工具与多渠道差异机制

### 4.1 工具分工（定义于 `agentic_search.py`）
1. `list_docs()`：列出全部政策标题、版本与条款数，并提示当前渠道是否存在差异覆盖。
2. `search_docs(query, top_k)`：融合口语同义词扩展（`SYNONYMS`）、中文双字切分与关键词加权的混合检索。
3. `read_section(document_title, keyword)`：按文档名与条款号/关键词精读完整原文（上限 1500 字/节），专治长表格与交叉引用。
4. `search_faq_cards(query)`：检索结构化高频规则卡片（标准金额、时限、例外条件）。
5. `get_channel_overrides()`：读取 `data/channels/<channel_id>.json` 中相对基础政策的差异条款。

### 4.2 多渠道“1 套基础库 + N 份差异”热加载机制
只需在 `data/channels/` 下放一个轻量 JSON（如 `data/channels/enterprise_vip.json`），写明与基础政策不同的条款即可：
- 无需重新切片、无需重新向量化，也无需重启服务（服务端按文件指纹自动热重载）；
- 前端顶部下拉框自动发现并展示新渠道；
- 切换渠道时自动清空当前多轮上下文，且缓存键隔离 `channel_id`，彻底杜绝跨渠道口径串台。

---

## 5. 可靠性、防幻觉与一致性设计

1. **一致性保障（解决“同一个问题问两次回答不一样”）**：
   - 模型采样温度固定为 `temperature=0.0`，收紧检索路径与措辞波动；
   - 首轮独立提问自动走线程安全 LRU 缓存（最多 500 条、24 小时 TTL），缓存键为 `kb_fingerprint | channel_id | api_base | model | normalized_question`；
   - 忽略首尾空格与中英文标点差异，复问时 `0.01s` 原样秒回、0 Token 消耗。
2. **热重载、自动失效与人工纠偏**：
   - `kb_fingerprint` 同时绑定 `data/kb.json` 与 `data/channels/*.json` 的 `mtime + size`，任意政策或差异文件更新后，服务端自动热重载最新内容并使旧缓存全部失效；
   - 多轮追问（`history` 非空）不走缓存，始终结合上下文重新推理；
   - 用户/坐席点击「标记需复核」触发 `POST /api/review`，立即精准清除该题缓存。
3. **防幻觉与容错护栏**：
   - 单步工具异常独立捕获隔离，不因某个工具报错导致整条检索链路崩溃；
   - `MAX_STEPS = 5` 硬上限，防止模型陷入无限检索循环；
   - 达到步数上限后强制收敛总结，严禁返回空答案。

---

## 6. 目录结构

```text
agentic-support-assistant/
├── agentic_search.py            # 核心 Agentic Search 引擎（5 大工具 + 缓存 + 模型解耦）
├── server.py                    # 零依赖 HTTP 服务端（/api/ask, /api/health, /api/channels, /api/review）
├── web/
│   └── index.html               # 单文件现代客服前端（查证链路可视化、渠道与模型一键切换）
├── data/
│   ├── kb.json                  # 虚构通用客服基础知识库（售后/会员/物流/企业采购）
│   └── channels/
│       └── enterprise_vip.json  # 虚构大客户渠道差异配置示例
├── eval/
│   ├── sample_questions.json    # 跨政策 + 差异覆盖 + 防幻觉评测集模板
│   └── run_eval.py              # 一键批量评测脚本
├── llm_config.example.json      # 模型配置模板（api_key 留空）
├── .gitignore                   # 强制忽略 llm_config.json / .env / 日志
├── LICENSE                      # MIT License
└── README.md
```

---

## 7. 评测与验证

项目内置轻量评测脚手架，覆盖 **跨政策复合题、子品牌差异覆盖题、防幻觉无规定陷阱题**：

```bash
# 1. 启动服务
python3 server.py

# 2. 另开终端运行批量评测
python3 eval/run_eval.py
```

建议按 6 个维度对你的真实业务评测集打分：
1. **结论准确性**（能办/不能办、红线拦截是否准确）
2. **金额与规则计算**（折扣、扣减、门槛是否精确）
3. **跨政策完整度**（是否漏掉关联政策与交叉引用）
4. **条款依据真实性**（引用条款是否存在于知识库原文）
5. **防幻觉诚实度**（未规定事项是否坚决拒答、不顺坡编造）
6. **系统稳定性与延迟**（零异常降级、无截断、复问缓存命中）

---

## 8. 扩展点

- **接入你的业务知识库**：替换 `data/kb.json` 中的 `chunks` 与 `faq_cards` 即可直接上线，无需改一行代码。
- **叠加语义向量检索**：在 `retrieve_chunks()` 中可自由接入本地 `bge-m3` 或外部 Embedding，与关键词检索做 RRF 融合。
- **扩展自定义工具**：在 `TOOLS_SCHEMA` 与 `_exec_tool()` 中增加只读业务查询工具（如查订单状态、查物流轨迹、算运费计算器），即可升级为“政策 + 实时订单”全能客服 Agent。

---

## 9. 路线图

- [x] 5 大只读工具的 Agentic Search 自主检索闭环
- [x] 1 套基础政策库 + N 份轻量 JSON 渠道差异覆盖（支持热重载、零重切、不串台）
- [x] `temperature=0.0` + 绑定知识库指纹的规范化 LRU 缓存 + 人工复核清缓存
- [x] 无 API Key 时的本地关键词检索优雅兜底
- [ ] **流式 SSE 推送**：前端实时逐条流式展示正在调用的工具与思考进展，进一步优化复杂题等待体感
- [ ] **多模态凭证预检**：支持上传订单截图、破损照片与电子发票 PDF，自动提取字段并联动政策核对
- [ ] **可选本地 Embedding 混合召回**：在保持零依赖默认模式的同时，支持可选挂载 `bge-m3` 增强语义召回
- [ ] **主动澄清反问机制**：当用户提问缺少关键前提（如未说明会员等级或订单渠道）时，先简明反问再精准作答

---

## 10. License

MIT — 欢迎学习交流、二次开发与商业项目复用。

---

## Star History

<a href="https://www.star-history.com/#fangzhongyin/agentic-support-assistant&Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=fangzhongyin/agentic-support-assistant&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://api.star-history.com/svg?repos=fangzhongyin/agentic-support-assistant&type=Date" />
   <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=fangzhongyin/agentic-support-assistant&type=Date" />
 </picture>
</a>
