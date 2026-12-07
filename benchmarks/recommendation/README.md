# 论文推荐固定评测 v1

2026-12-07 建立。固定 10 道中文研究问题、22 条公开检索词、61 篇公开论文及其 arXiv 版本。题目覆盖机械臂、三维渲染、文本检索、推测解码、离线强化学习和长序列模型。Q04 检查发表时间窗，Q10 检查证据不足时是否会误报直接命中。开发题 6 道，留出对照题 4 道。新增题或修订标签须另存新版本，保留 v1 的历史可比性。标签由 Codex 逐条对照公开摘要和任务条件整理，尚待研究者独立复核。

## 评分

每题最多推荐 3 篇。在固定候选集内，用 0–3 档相关性标签计算 nDCG@3（相关论文越靠前越高）。每出现一篇误标为直接相关的论文，题目得分在排序分基础上再扣三分之一。没有直接答案的题，留空或只给有依据的方法参考得 100 分，出现误判或偏题推荐得 0 分。总分为逐题平均。记录直接相关数量、误判数和留出题得分。

## 2026-12-07

| 改动 | 十题均分 | 留出题均分 | 直接相关 | 误标直接相关 |
| --- | ---: | ---: | ---: | ---: |
| BGE-M3 + PaperFlow + 原 SOL 摘要审查 | 88.00 | 73.55 | 25 | 1 |
| 原初排 + 更严格的 SOL 审查提示词 | 80.17 | 84.11 | 21 | 0 |
| 原审查 + BM25 和 PaperFlow 排名融合 | 94.00 | 84.99 | 26 | 0 |
| 原审查 + 仅用 BM25 再排 | 95.74 | 89.36 | 26 | 0 |

前两轮使用已登录本机 Codex 的 `gpt-6.2-sol` high，分别完成 10 次摘要审查。固定输入复用原 BGE-M3 向量与 PaperFlow 分数。在排序对比中复用同一批原版 SOL 摘要判断，避免把模型输出波动算成排序收益。这组候选经已知相关性和干扰项筛选，评估标题和摘要上的推荐次序与适用性；未测从开放索引召回论文的概率、论文 PDF 获取或深读质量。

默认采用融合排序。它保留了 PaperFlow 语义顺序的作用，固定小样本中的纯 BM25 优势留作后续检索实测对照。严格提示词收紧了方法借鉴和直接证据的区分，但在机器人记忆和推测解码题中过度过滤，所以维持原提示词。实验差异见 [strict-prompt-experiment.patch](strict-prompt-experiment.patch)。

同日用在线 arXiv 各试搜一次。机器人记忆题返回 10 篇，其中 3 篇是固定题已知的相关论文；动作扩散题返回 10 篇，其中 2 篇是已知相关论文；长序列题遇到连接错误。这个抽查只记录索引表现，不并入十题分数。

## 复跑

使用包含论文阅读组件的 Python，设置 `PYTHONPATH=src`、`NEUROEI_AI_BACKEND=sol-high` 和已登录的 `NEUROEI_AI_CODEX_RUNNER`。保存到独立目录。运行 `fetch.py` 固定摘要版本，`run.py --model` 跑当前代码，或用 `--replay-scores` 保持之前的 PaperFlow 分数并重新调用模型。比较参照以历史输出文件为准，新模型调用可能产生不同结果。

```powershell
python benchmarks/recommendation/fetch.py snapshot.json
python benchmarks/recommendation/run.py --snapshot snapshot.json --model <BGE-M3目录> --output <新结果目录>
python benchmarks/recommendation/compare.py --snapshot snapshot.json --baseline <原审查结果目录> --output comparison.json
```

逐题结果见 [scores-20261207.json](scores-20261207.json)。重复实验继续追加同一份记录，保留每轮的模型、候选快照、配置、分数及错误，禁止把缺失的题当作零分或把部分均分冒充十题总分。
