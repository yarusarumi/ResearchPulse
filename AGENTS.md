# ResearchPulse 回归检查

| 用户可见行为 | 验证 |
| --- | --- |
| 窄窗内可以到达三步工作流，品牌与顶部操作不折行。推荐轮播只显示当前论文的一个标题。 | `tests/test_desktop_codex_portal.py` 的 Edge 用例，设置 `NEUROEI_BROWSER_TESTS=1`。 |
| 深读已有可用结果时，日报邮件仍显示推荐数、深读数和内容。 | `tests/test_recommendation_events.py` 的综合异常回归与 `tests/test_project_daily_automation.py` 的邮件内容验证。 |
| 自动日报的推荐任务重启后复用已保存的论文结果，报告只投递一次。 | `tests/test_project_daily_automation.py` 中断排序、深读和发信交接的回归。 |
