# ResearchPulse 测试库维护

| 用户可见行为 | 验证 |
| --- | --- |
| 窄窗内可以到达三步工作流，品牌与顶部操作不折行。推荐轮播只显示当前论文的一个标题。 | `tests/test_desktop_codex_portal.py` 的 Edge 用例，设置 `NEUROEI_BROWSER_TESTS=1`。 |
| 深读已有可用结果时，日报邮件仍显示推荐数、深读数和内容。 | `tests/test_recommendation_events.py` 的综合异常回归与 `tests/test_project_daily_automation.py` 的邮件内容验证。 |
| 自动日报的推荐任务重启后复用已保存的论文结果，报告只投递一次。 | `tests/test_project_daily_automation.py` 中断排序、深读和发信交接的回归。 |

## 维护约定

- 每次改功能前先查看下表和现有用例。明确要保护的用户行为、出错时的后果以及合适的验证层次。修复缺陷时优先用原用例复现，缺少覆盖再增加最小回归。
- 同一行为在一个地方维护核心断言。输入不同而预期规则相同的用例用参数化。只有涉及真实接口、进程、浏览器或持久化边界时才增加跨层验证。合并重复用例前核对其独有的失败条件。
- 复用 `tests/recommendation_samples.py` 和 `tests/feishu_samples.py` 的模拟数据。数据目录使用 pytest 的临时路径。外部模型、飞书、文献服务和 SMTP 使用本地替身，不触发真实付费调用或邮件投递。回放私有资料只在本机只读进行，不提交数据或截图。
- 修改后运行关联用例。交付前检查整套回归，并列明未运行的部分。新增功能域或验证入口变化时同步更新此表。保留实际失败场景，避免靠重复断言或用例数量衡量覆盖。

## 用例分工

以下文件均在 `tests/` 下。

| 行为 | 主要用例 |
| --- | --- |
| 本机登录、配置、凭据跨进程读取、模型选择 | `test_desktop.py`、`test_desktop_models.py`、`test_desktop_codex.py` |
| 模型调用、额度切换、取消与结构化输出 | `test_ai_backend.py`、`test_codex_model_client.py` |
| 飞书授权、来源读取和图片缓存 | `test_feishu_user_auth.py`、`test_feishu_image_progress.py` |
| 项目背景生成、批次续跑和精确引用 | `test_project_brief.py`、`test_project_understanding_resume.py` |
| 来源设置、检索补查、论文身份与全文版本 | `test_literature_preferences.py`、`test_discovery_adaptive.py`、`test_discovery_codex.py`、`test_openalex_pdf.py` |
| 推荐快照、补读、综合、引文显示与反馈版本 | `test_recommendation_events.py` |
| 每日调度、邮件格式、失败补发和并发去重 | `test_project_daily_automation.py` |
| 工作台接口与浏览器、历史检索、原文加载和窄屏操作 | `test_desktop_codex_portal.py` 及同名 `.cjs` |
| 飞书首次配置与本机回调 | `test_feishu_onboarding.py` 和 `feishu_onboarding.cjs` |
| 便携更新、备份、出错回滚和用户数据保留 | `test_desktop_update.py` |

## 运行

在项目根目录使用带开发依赖的 Python。日常运行 `python -m pytest -q`，查看用例运行 `python -m pytest --collect-only -q`。浏览器检查需要 Windows、Edge、Node.js 和可被 Node 解析的 Playwright。完整回归在 PowerShell 中执行以下命令。

```powershell
$env:NEUROEI_BROWSER_TESTS = '1'
$env:NEUROEI_BROWSER_CHANNEL = 'msedge'
python -m pytest -q --durations=6
```

浏览器测试使用隔离的临时研究台。可选设置 `NEUROEI_QA_SCREENSHOTS` 指向本机的截图目录。模拟回归不验证第三方服务当日是否可用，也不评价推荐论文的科研价值。检索质量另见 `benchmarks/recommendation/`。
