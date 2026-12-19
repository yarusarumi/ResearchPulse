# ResearchPulse 测试库维护

| 用户可见行为 | 验证 |
| --- | --- |
| 窄窗内可以到达三步工作流，品牌与顶部操作不折行。推荐轮播只显示当前论文的一个标题。 | `tests/test_desktop_codex_portal.py` 的 Edge 用例，设置 `NEUROEI_BROWSER_TESTS=1`。 |
| 深读已有可用结果时，日报邮件仍显示推荐数、深读数和内容。 | `tests/test_recommendation_events.py` 的综合异常回归与 `tests/test_project_daily_automation.py` 的邮件内容验证。 |
| 开机代理延迟、跨日补跑和任务重启均按北京时间去重，补查只选目标日期，复用已保存结果，报告只投递一次。 | `tests/test_project_daily_automation.py` 中断排序、深读和发信交接的回归。 |

## 维护约定

- 每次改功能前先查看下表和现有用例。明确要保护的用户行为、出错时的后果以及合适的验证层次。修复缺陷时优先用原用例复现，缺少覆盖再增加最小回归。
- 同一行为在一个地方维护核心断言。输入不同而预期规则相同的用例用参数化。只有涉及真实接口、进程、浏览器或持久化边界时才增加跨层验证。合并重复用例前核对其独有的失败条件。
- 每个功能维护一套可重复回放的输入、外部响应与预期行为，优先扩展下表对应的用例。复用 `tests/recommendation_samples.py`、`tests/feishu_samples.py` 和 `tests/model_samples.py`。数据目录使用 pytest 的临时路径。只提交合成数据和必要的公开元数据，禁止提交私人日报、令牌、真实会话、邮箱、模型请求日志或本机数据库。
- 回放时重新生成请求，在模型 HTTP 发送前或 Codex 启动前核对问题、证据、身份、预算等关键字段，再返回固定响应，执行真实解析、校验和保存。缓存不匹配直接失败，禁止自动访问实际模型、飞书、文献服务和 SMTP。请求、版本或证据变化时同时检查旧缓存能否继续使用，不要用一次成功输出覆盖旧的失败用例。
- 修改后运行关联用例。交付前检查整套回归，并列明未运行的部分。新增功能域或验证入口变化时同步更新此表。保留实际失败场景，避免靠重复断言或用例数量衡量覆盖。

## 用例分工

以下文件均在 `tests/` 下。

| 行为 | 主要用例 |
| --- | --- |
| 本机登录、配置、凭据跨进程读取、模型选择 | `test_desktop.py`、`test_desktop_models.py`、`test_desktop_codex.py` |
| 模型调用、额度切换、取消与结构化输出 | `test_ai_backend.py`、`test_codex_model_client.py` |
| 命令行采集、证据导出、项目导入与周报边界 | `test_cli_inspection.py`、`test_cli_replay.py` |
| Linux 控制器配置、启动条件与子进程环境 | `test_controller_replay.py` |
| 飞书授权、刷新失败分类、目录分页、多日共用文档的补查、跨年日报、异常文件和图片缓存 | `test_feishu_user_auth.py`、`test_feishu_folders.py`、`test_feishu_image_progress.py` |
| 项目背景生成、批次纠错、冲突双方保留、问题合并、图文证据 | `test_project_brief.py`、`test_project_understanding_resume.py`、`test_journal_evidence.py` |
| 项目编辑、导入修订、方向停启和排程、删除保护及历史 | `test_workspace_replay.py` |
| Markdown、手工媒体、公众号正文、视频字幕及版本关联 | `test_import_replay.py`、`test_media_sources.py` |
| 方向生成、检索词缓存、日报日期、手动选段和图片转写 | `test_workflow_replay.py` |
| 来源设置、检索补查、论文身份与全文版本 | `test_literature_preferences.py`、`test_discovery_adaptive.py`、`test_discovery_codex.py`、`test_openalex_pdf.py` |
| 内置期刊与会议索引、arXiv、PubMed 精确补查 | `test_source_replay.py` |
| 独立索引验证、重查、来源身份、按 Retry-After 等待和停机 | `test_source_fallback.py` |
| 网页检索范围、订阅解析、出版版本和论文标识核对 | `test_web_replay.py`、`test_metadata_replay.py` |
| 同文去重、摘要审查隔离、明确的证据要求、多问题优先级与综述覆盖 | `test_recommendation_quality.py` |
| 原始索引回包、时间窗、媒体标识去重、PubMed 原文补查、跨源引用、排序故障、索引和联网补查同时超时后的候选保留与缓存重试 | `test_discovery_integration.py` |
| 引文与数字边界、表格编号和跨版本证据 | `test_reading_integrity.py`、`test_cached_selection.py` |
| 本地读取和排序的派发、输入校验及超时 | `test_local_inference.py` |
| 扩展检索词、一跳引文补查、阅读缓存身份和预算 | `test_search_replay.py` |
| 摘要审查、模型异常、PaperQA 本机转发、长文选段、PDF 页码、跨论文综合 | `test_model_replay.py` |
| HTML 表格、PMC、补充材料、证据溯源与数字核验 | `test_readers_replay.py` |
| 原始 HTML、PDF 传输完整性、页码、公式与正文解析 | `test_raw_readers.py` |
| 深读选段、图表与方法段去重补查、扫描件逐页 OCR 与原图覆盖、阅读缓存与实验建议 | `test_deep_reading_replay.py`、`test_visual_proposal_replay.py` |
| 跨论文综合的证据归属、训练种子数、反证数值和评测标签 | `test_quality_evaluation.py` |
| 任务运行记录、异常分类和恢复诊断 | `test_run_diagnostics.py` |
| 任务取消、重新提交、补读中断与历史时间窗 | `test_job_lifecycle.py` |
| 推荐任务交接、确认中断、项目归属与候选子集 | `test_job_handoff.py` |
| 推荐任务续跑、并发写入、原文版本与断传 | `test_worker_replay.py`、`test_recommendation_reader.py` |
| 推荐快照、补读、综合、引文显示与反馈版本 | `test_recommendation_events.py` |
| 每日调度、邮件格式、失败补发和并发去重 | `test_project_daily_automation.py` |
| 邮件投递确认、验证链接和网页账号流程 | `test_email_replay.py` |
| 方向周报的日期范围、内容复用、迟到日报与反馈 | `test_weekly_replay.py` |
| 命令行方向日报、项目报告、候选池版本和失败恢复 | `test_direction_replay.py` |
| 命令行项目导入、事实变更、审批和反馈隔离 | `test_profile_replay.py` |
| 命令行日期统计、补跑识别、启动配置与候选池检查 | `test_cli_replay.py`、`test_cli_inspection.py` |
| 工作台接口、每日检查和投递状态、连续失败与重试提醒、扫描件覆盖、历史检索、原文加载和窄屏操作 | `test_desktop_daily.py`、`test_desktop_codex_portal.py` 及同名 `.cjs` |
| 账号管理、会话过期和撤销、报告与资料归属、工作区历史异常 | `test_portal_replay.py` |
| 远程排序的版本匹配、中断恢复和结果接收 | `test_remote_ranking.py` |
| 远程阅读的版本、断传、原子写入与超时 | `test_remote_reader.py`、`remote_samples.py` |
| 远程评审连接、转发中断与关闭 | `test_review_tunnel.py` |
| 推荐留出题与保留题、深读引文校准、逐篇实验检查及评分 | `test_benchmark_replay.py` |
| 补充对照筛选、严格格式与证据身份、卡片与日报中的适用条件 | `test_recommendation_quality.py`、`test_model_replay.py`、`test_desktop_codex_portal.cjs`、`test_project_daily_automation.py` |
| 飞书首次配置与本机回调 | `test_feishu_onboarding.py` 和 `feishu_onboarding.cjs` |
| 便携补丁的界面与报告模板、更新备份、出错回滚和用户数据保留 | `test_desktop_update.py` |

## 运行

在项目根目录使用带开发依赖的 Python。每次功能改动后运行 `python -m pytest --fast -q`。快速模式会收集新增用例，排除标有 `process` 的真实进程与浏览器检查，屏蔽外部连接、真实 SMTP 和子进程，只允许本轮临时 HTTP 服务器。它降低测试口令计算成本，关闭临时 SQLite 库的同步刷盘，缩短测试服务器的退出等待。正常运行不改变这些设置。

用 `python -m pytest --collect-only -q -m process` 核对快速模式之外的测试。新增功能先为核心行为提供快速回放，只有确实依赖独立进程的部分才标注 `@pytest.mark.process`。交付前在 Windows 上使用 Edge、Node.js 和可被 Node 解析的 Playwright 运行完整回归。

```powershell
$env:NEUROEI_BROWSER_TESTS = '1'
$env:NEUROEI_BROWSER_CHANNEL = 'msedge'
$env:NEUROEI_QA_SCREENSHOTS = Join-Path $env:RP_STAGE ("images-" + (Get-Date -Format 'yyyyMMdd-HHmmss-fff'))
python -m pytest -q --durations=6
```

浏览器测试使用隔离的临时研究台。运行前把 `RP_STAGE` 设为本机归档目录，或直接指定独立的 `NEUROEI_QA_SCREENSHOTS` 目录。每轮保留工作台、飞书两种回调的桌面及窄屏截图，失败后保留现场，复跑换目录。截图、测试日志与覆盖率结果一起存放在仓库外，不收录真实用户信息。模拟回归不验证第三方服务当日是否可用。固定题与留出集完整性、无直接答案时的参考补位、关键论文漏荐、图表定位和评审计分在 `tests/test_benchmark_replay.py` 中回归。推荐与深读评测口径见 `benchmarks/recommendation/README.md`。

## 来源样本维护

期刊候选表在 `src/neuroei/journal_catalog.json`，保存正式刊名及已核对的 ISSN。离线样本 `tests/fixtures/crossref_journals.json` 每行依次保存用户输入、Crossref 论文登记刊名、查询 ISSN、样本 DOI。首批于 2026-12-14 按刊号逐项核对。新增时使用能实际读到匹配论文的公开索引或出版方，保留正确样本和容易混淆的相邻来源。JMLR 的官网订阅单独回放，保留仅有年份的日期精度。无须缓存全文和作者资料。预印本需要同时核对类型和登记平台，bioRxiv、medRxiv 共用 DOI 前缀。

变更来源时，除了成功路径，还要模拟主索引无记录、限流或超时。按用户流程验证添加、保存、重新读取、查询和日期过滤。无有效样本时不写入用户设置。索引响应可使用合成题名和作者，保留真实的字段层级与标识符类型。
