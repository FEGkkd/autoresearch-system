# Research Alpha Engine

把科研选题从"靠灵感"变成**可计算、可搜索、可评估、可回测**的系统工程。

```
论文采集 → 结构化抽取(逐字原文证据) → 科研范式归纳 → 知识图谱 → 空白/矛盾/机制缺失发现
        → 约束组合穷举 + 启发式扩展 → 多维确定性评分 + 独立置信度 → 去重/帕累托排序
        → LLM 深度评审(可选) → 研究计划 + 最小验证实验 → 时间切片回测 → 真实结果回流校准
```

> **状态：可运行的端到端 MVP。** 所有模块都有真实后端实现与自动化测试，但规则抽取器仍是启发式的，
> 评分权重的预测力需要用你所在领域的真实回测来校准（见"回测"一节的诚实说明）。

## 核心原则

| 原则 | 实现方式 |
|---|---|
| 不伪造论文/引用/结果 | 论文只来自真实数据源（arXiv / OpenAlex / Semantic Scholar），缺失字段保持为空；每个抽取元素保存**逐字证据与字符偏移**，入库前校验 `text[start:end] == evidence`；LLM 给出的引文若在原文中找不到即丢弃并计数；研究计划只能引用快照里真实存在的论文 id |
| 评分有依据 | 每个分数都由语料计数推导，并与原始计数一起存储（`features`：共现数、支持度、近期竞争论文数、数据集数…），可逐项审计 |
| 确定性优先 | 组合穷举、初筛、评分、聚类全部是确定性算法（相同输入 → 相同输出，有测试保证）；LLM 只做语义抽取与深度分析，且结果与确定性分数分开存放 |
| 防未来信息泄漏 | 所有分析模块只能通过 `CorpusView` 读数据；设置截止日期后视图只包含截止日**之前**发表的论文，并隐藏引用数（API 返回的是"今天"的引用数）；违反即抛 `LeakageError` |
| 真实模式 / 演示模式 | `RAE_MODE=real`（默认）禁止加载演示数据并在列表中隐藏演示领域；`RAE_MODE=demo` 允许加载**合成**语料，所有演示记录 `is_demo=true`、标题以 `[DEMO]` 开头、领域名以 `DEMO` 开头 |

## 快速开始

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
rae init-db
```

### 真实数据（机器人 / 具身智能示例）

```bash
rae domain-add "Embodied AI"
rae domain-relevance "Embodied AI" --any embodied --any "robot*" --context "manipulat*" --context "locomot*" --context "grasp*"
rae ingest "Embodied AI" --source arxiv --since 2026-01-01 --until 2026-01-31 --max-papers 10000 \
  -q 'cat:cs.RO AND (all:embodied OR all:manipulation OR all:locomotion)'   # 按月窗口，直到 fetched == source_total
rae ingest "Embodied AI" --source openalex --since 2026-01-01 --until 2026-03-31 -q 'embodied AND robot'
rae coverage "Embodied AI"                   # 每月/每来源/每会议的覆盖情况
rae extract "Embodied AI"                    # 规则抽取器（离线、确定性）
rae snapshot "Embodied AI" --paradigms 40    # 范式 + 图谱 + 发现 + 选题 + 评分
rae paradigms 1                              # 查看范式层级
rae topics 1 --limit 30                      # 选题排行榜
rae plan <topic_id>                          # 研究计划 + 最小验证实验
rae backtest "Embodied AI" --cutoff 2022-01-01 --cutoff 2023-01-01 --horizon-days 730 --calibrate
rae ingest "Embodied AI" --source arxiv -q '...' --mode update   # 之后的增量更新
```

或一条命令跑完整流水线（作为可断点续传的任务）：

```bash
rae pipeline "Embodied AI" --source arxiv --source openalex -q "embodied ai robot manipulation" --max-papers 1500
rae jobs list
rae jobs resume <job_id>     # 中断/失败后从检查点继续，已完成的步骤不会重跑
```

### 演示模式（合成数据，离线）

```bash
RAE_MODE=demo rae demo seed
RAE_MODE=demo rae snapshot 1 --include-demo
RAE_MODE=demo rae serve        # http://127.0.0.1:8000  (API 文档 /docs)
```

### Docker

```bash
cp .env.example .env
docker compose up -d --build                 # API + PostgreSQL，真实模式
RAE_MODE=demo docker compose up -d --build   # 演示模式
```

## 功能清单与对应模块

| # | 需求 | 模块 |
|---|---|---|
| 1 | 大规模采集、增量更新、去重、全文解析 | `sources/`（arXiv/OpenAlex/S2，插件可扩展）、`ingest/service.py`（按页提交的游标检查点、`backfill`/`update` 两种模式）、`ingest/dedup.py`（DOI / arXiv id / OpenAlex / S2 id / 规范化标题 / SimHash+作者重叠）、`ingest/fulltext.py`（开放获取 PDF → 文本 → 章节） |
| 2 | 结构化抽取并保留原文证据 | `extract/rule_extractor.py`（离线确定性）、`extract/llm_extractor.py`（LLM，逐字校验）、`extract/schema.py`（7 类元素：对象/问题/方法/理论/变量/数据集/结论，结论带正负极性） |
| 3 | 范式归纳、聚类、合并、拆分、层级 | `paradigm/induce.py`（元素加权 TF-IDF → SVD → Ward/MiniBatch-KMeans；家族层 → 范式层；c-TF-IDF 标签与签名；`merge_paradigms` / `split_paradigm`） |
| 4 | 知识图谱 | `graph/kg.py`（13 种类型化关系，如 method–addresses→problem、method–evaluated_on→dataset，每条边带证据论文 id） |
| 5 | 约束组合、穷举、启发式搜索 | `topics/generate.py`：方法×问题全量矩阵枚举（约束：最小支持度、最大已有共现、结构合理性>0），对高分对做集束扩展到对象三元组，方法组合，范式迁移，基于发现的选题 |
| 6 | 空白、矛盾、机制缺失、跨领域迁移 | `topics/findings.py` |
| 7 | 百万级候选管理、分级筛选、语义去重 | 流式生成 + 5000 条批量写入、`max_candidates` 上限、`tier` 分级（0 初筛淘汰 / 2 已评分 / 3 LLM 评审 / 4 已出计划）、组件集合 + TF-IDF 余弦去重 |
| 8 | 多维评分、独立置信度、权重调整、多目标排序 | `scoring/features.py`（新颖性、合理性、势头、可行性、影响、低竞争；置信度单独计算）、`/rescore` 与权重档案、帕累托分层 |
| 9 | 研究计划与最小验证实验 | `planning/plan.py`（基线/数据集/指标/理论工具全部取自图谱；可选 LLM 润色，非法引文会被剔除） |
| 10 | 时间切片回测防泄漏 | `core/corpus.py`、`backtest/runner.py`（与随机、流行度、仅新颖性基线对比；P@k、NDCG@k、AUC、各特征 AUC；滚动多截止点） |
| 11 | 领域地图、范式图谱、空白矩阵、排行榜、趋势 | `analytics/views.py` + `/api/...` + `/` 看板 |
| 12 | 多领域、多模型、本地部署、插件 | 领域隔离；LLM 提供方 `none` / `anthropic` / `openai_compatible`（Ollama、vLLM 等本地模型）；入口点插件组 `rae.sources` / `rae.extractors` / `rae.llm_providers` |
| 13 | 真实结果、失败案例、成本记录与校准 | `outcomes/service.py`（记录状态、失败原因、人时、费用、算力；用逻辑回归从结果或回测重新拟合权重） |

工程要求：模块化（每个模块独立测试）；任务断点续传、失败重试、并行（线程池抽取/评审）、HTTP 响应缓存与 LLM 响应缓存、LLM 预算硬上限（调用前按最坏情况预估，超出即拒绝）与费用台账；Alembic 迁移；OpenAPI 文档（运行时 `/docs`，静态 `docs/openapi.json`）；pytest；Docker。

## 评分说明

所有维度 ∈ [0,1]，全部来自（时间切片后的）语料计数：

- **novelty**：`exp(-同时包含全部组件的论文数/1.5)`
- **plausibility**：方法–问题二部图上做度归一化后的二阶链接预测（相似方法解决过这个问题 / 该方法解决过相似问题）
- **momentum**：组件近 2 年出现频率相对其历史平均速率的增长
- **feasibility**：问题已关联的数据集/基准数量 + 方法成熟度
- **impact**：问题/对象社区规模（对数归一）
- **low_competition**：近 12 个月把该方法用于相同或高度相似问题的论文数（越少越好）
- **confidence（独立于得分）**：组件最小支持度 × 抽取覆盖率 × 抽取置信度

默认权重见 `scoring/features.py::DEFAULT_WEIGHTS`，可通过权重档案调整，或由回测/真实结果校准。

## 回测（请先读这一节）

`rae backtest` 只用截止日前的论文构建完整快照（范式、图谱、选题、评分），再看截止日之后 `horizon` 内的论文是否"实现"了某个选题（出现同时包含全部组件的论文），并与随机、流行度、仅新颖性三个基线比较。每次回测都会记录泄漏检查结果（训练集最大日期、引用数已隐藏、未使用 LLM）。

回测还会报告 `auc_within_popularity_deciles`：在"热度"相近的候选内部比较排序，用来回答"打分是否提供了热度之外的信息"。在灵巧手 2025–2026 真实数据上（截止 2026-01 / 2026-04），模型 AUC 0.73–0.77，高于随机，但低于按热度排序（0.78–0.83），所以必须看这个分层指标并做校准。

诚实说明：在合成演示语料上，**默认权重的排序 AUC 约为 0.4–0.5，与随机相当**；单项特征里 momentum 与 low_competition 有区分度（AUC≈0.6–0.75），其余没有。这正是需要回测和 `--calibrate` 的原因：先在你自己的领域上回测，再用校准后的权重档案打分，并用更晚的截止日做样本外验证。不要把未经回测的默认分数当作结论。

## LLM（可选）

```bash
pip install -e ".[anthropic]"
ant auth login            # 或设置 ANTHROPIC_API_KEY
export RAE_LLM_PROVIDER=anthropic RAE_LLM_MODEL=claude-opus-5-5 RAE_LLM_BUDGET_USD=5
rae extract "Embodied AI" --extractor llm --limit 200
rae review <snapshot_id> --top-k 20
```

- Anthropic 提供方使用 JSON Schema 结构化输出，并默认开启服务端拒答回退（`server-side-fallback-2026-07-01`，`fallbacks="default"`）。
- 本地模型：`RAE_LLM_PROVIDER=openai_compatible RAE_LLM_BASE_URL=http://localhost:11434/v1 RAE_LLM_MODEL=qwen2.5`；本地模型可把单价设为 0。
- 回测默认不使用 LLM：模型的训练数据可能晚于截止日，会造成泄漏。

### 不用 API key 的复核（离线复核）

```bash
rae review-export <snapshot_id> --top-k 200 --out review_in.jsonl   # 前 200 名及其原文证据
# 由人（或在对话里由 Claude）逐条判断，写成 JSON 行：
# {"topic_id": 123, "verdict": "promising|uncertain|weak", "coherent": true, "issues": ["..."], "note": "..."}
rae review-import review_out.jsonl --reviewer "claude (chat review)"   # 写回并重排
```

复核结论与 LLM 复核存放在同一字段，注明复核人；不改动确定性分数。被判为 weak 或"组件不成立"（coherent=false）的选题排到最后（不删除），排行榜的 `llm_verdict` 列显示结论。

重新抽取或重建快照后，旧的复核可以带到新快照上（按选题类型 + 组件名匹配，匹配不到的会列出）：

```bash
rae review-import docs/reviews/dexterous-r10.jsonl --reviewer "claude (chat review)" --snapshot <新快照id>
```

`docs/reviews/dexterous-r10.jsonl` 是对灵巧手第 10 轮前 200 名的逐条复核（6 个有希望、53 个待定、141 个偏弱）。

## 目录结构

```
src/rae/
  config.py            环境变量配置（RAE_*）
  db/                  SQLAlchemy 模型、会话、迁移入口
  migrations/          Alembic 迁移
  sources/             数据源适配器 + 带重试/限速/缓存的 HTTP 客户端
  ingest/              去重合并、增量采集、全文解析
  extract/             规则/LLM 抽取器、证据校验、概念规范化
  core/                文本工具、时间切片语料视图（防泄漏）
  paradigm/ graph/ topics/ scoring/ planning/ backtest/ outcomes/ analytics/
  llm/                 提供方、缓存、预算、台账
  jobs/                持久化任务、检查点、重试、后台执行
  api/                 FastAPI 路由 + 看板
  demo/                合成演示语料（明确标注）
  cli.py               命令行
tests/                 pytest（fixtures 为手写的合成 API 响应）
```

## 开发

```bash
pip install -e ".[dev]"
pytest -q && ruff check src tests
python scripts/export_openapi.py      # 更新 docs/openapi.json
alembic revision --autogenerate -m "..."   # 修改模型后
```

灵巧手方向的完整查询包（含在真实数据上踩过的坑）见 [docs/query-packs/dexterous-hands.md](docs/query-packs/dexterous-hands.md)。
开发任务清单见 [TASKS.md](TASKS.md)，架构见 [docs/architecture.md](docs/architecture.md)。

## 许可证

Apache-2.0
