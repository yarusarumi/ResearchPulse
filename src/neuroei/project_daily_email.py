"""Render and send the saved daily recommendation and reading report."""
from datetime import datetime
from html import escape
from urllib.parse import urlencode, urlsplit
from zoneinfo import ZoneInfo

from . import account_email, accounts
from .execution import WorkflowBusy, project_lock
from .models import now

TZ = ZoneInfo("Asia/Shanghai")
STATUS = {"completed": "已完成", "partial": "请查看本次运行说明", "skipped": "已跳过",
          "failed": "失败", "unavailable": "全文不可用", "canceled": "已停止"}
REASONS = {
    "no_update": "昨天没有新增或更新的日报，已跳过检索和深读。",
    "no_results": "已分析日报，本次检索没有找到符合条件的论文。",
    "discovery_incomplete": "可在研究台查看本次检索范围与来源状态。",
    "source_failed": "本次未能读取日报，请在研究台检查飞书授权和文件夹权限。",
    "upstream_failed": "日报分析未完成，详情见研究台。",
    "context_too_large": "项目资料超出本次处理范围，未能完成日报分析。",
    "budget_exhausted": "本次处理预算已用完，已保存的内容见下方或研究台。",
    "paper_version_unresolved": "尚未核实全文版本，暂无法深读。",
    "analysis_failed": "本次未能生成该篇的深读结果。",
    "canceled": "本次任务已停止。",
    "canceled_by_user": "本次任务已停止。",
    "insufficient_cited_papers": "可引用的论文少于两篇，本次未进行跨论文综合。",
    "no_question_with_multiple_cited_papers": "没有同一问题得到多篇论文的引用支持，本次未进行跨论文综合。",
    "synthesis_failed": "本次未能生成跨论文综合。已有单篇结果见上文。",
    "model_budget_unavailable": "本次剩余模型用量不足，未生成跨论文综合。",
    "input_budget": "本次综合所需资料超出处理范围。",
}
CLAIM_KINDS = {"paper_conclusion": "论文结论", "author_interpretation": "作者解释",
               "inference": "推断", "system_inference": "推断"}
SYNTHESIS_KINDS = {"transferable_method": "可借用的方法", "comparison": "论文之间的差异",
                   "open_question": "仍待核实", "experiment_proposal": "建议补测"}
RECOMMENDATION_BASES = {"title": "论文标题", "abstract": "论文摘要", "fulltext": "论文正文选段"}


def _public_url(links):
    for link in links:
        if not link or any(ch.isspace() for ch in link):
            continue
        try:
            url = urlsplit(link)
        except ValueError:
            continue
        if url.scheme in ("https", "http") and url.hostname and not url.username and not url.password:
            return link
    return ""


def _questions(ids, numbers):
    return "、".join(f"问题 {numbers[qid]}" for qid in ids if qid in numbers)


class _Digest:
    """Keep both MIME alternatives in the same reading order."""
    def __init__(self):
        self.text = []
        self.html = [('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
                     '<meta name="viewport" content="width=device-width, initial-scale=1"></head>'
                     '<body style="margin:0;background:#f2f5f6">'
                     '<div style="max-width:640px;margin:auto;padding:22px 18px;background:white;'
                     'font:16px/1.7 Arial,Microsoft YaHei,sans-serif;color:#203340;overflow-wrap:anywhere">')]

    def heading(self, text, *, main=False):
        self.text.extend(["", text])
        tag = "h1" if main else "h2"
        style = ("font-size:23px;margin:4px 0" if main else
                 "font-size:18px;margin:22px 0 8px;padding-top:14px;border-top:1px solid #d5dfe4")
        self.html.append(f'<{tag} style="{style};line-height:1.4;color:#123c4a">{escape(text)}</{tag}>')

    def line(self, text, label="", *, small=False):
        self.text.append(f"{label}：{text}" if label else text)
        prefix = f'<strong style="color:#08685f">{escape(label)}　</strong>' if label else ""
        style = "font-size:14px;color:#506471;" if small else ""
        self.html.append(f'<p style="{style}margin:6px 0">{prefix}{escape(text)}</p>')

    def links(self, *items):
        links = []
        for label, url in items:
            if url:
                self.text.append(f"{label}：{url}")
                links.append(f'<a style="color:#066961" href="{escape(url)}">{escape(label)}</a>')
        if links:
            self.html.append('<p style="margin:10px 0;font-size:15px">' + '　·　'.join(links) + '</p>')

    def parts(self):
        return "\n".join(self.text), "\n".join(self.html) + "</div></body></html>"


def _highlight(analysis, question_ids):
    claims = {row["claim_id"]: row for row in analysis.get("claims", [])}
    relevance = analysis.get("relevance_to_questions") or {}
    relevant = {cid for qid in question_ids for cid in relevance.get(qid, [])}
    order = [*analysis.get("findings", []), *analysis.get("methods", []), *claims]
    choices = [claims[cid] for cid in dict.fromkeys(order) if cid in claims]
    return min(choices, key=lambda row: (row["claim_id"] not in relevant,
                                        row.get("kind", "paper_conclusion") != "paper_conclusion"), default=None)


def _paper_link(paper, analysis, claim):
    pdf = _public_url(paper.get("fulltext_links") or [])
    path = urlsplit(pdf).path.lower()
    if claim and (path.endswith(".pdf") or path.startswith("/pdf/")):
        evidence = {row["evidence_id"]: row for row in analysis.get("evidence", [])}
        for support in claim.get("supports", []):
            source = evidence.get(support.get("evidence_id"), {})
            for row in source.get("provenance", []):
                page = row.get("page_no")
                if isinstance(page, int) and page > 0:
                    return f"原文第 {page} 页", f"{pdf.split('#', 1)[0]}#page={page}"
    return "论文原文", _public_url(paper.get("original_links") or []) or pdf


def _paper_summary(report, item, analysis, error, numbers, covered):
    ids = item.get("question_ids", [])
    review = item.get("applicability_review") or {}
    claim = _highlight(analysis, ids)
    meta = [_questions(ids, numbers) if len(numbers) > 1 else ""]
    if review.get("applicability") == "reference":
        meta.append("补充对照 · 条件有差异" if review.get("coverage") == "complementary" else "方法借鉴 · 条件有差异")
    if claim:
        meta.append(f"深读摘选 · 共 {len(analysis['claims'])} 条结论")
    else:
        meta.append(RECOMMENDATION_BASES.get(item.get("basis"), ""))
        meta.append({"unavailable": "全文暂不可用", "failed": "本次深读失败"}.get(
            analysis.get("status"), REASONS.get(error, "暂无深读结论")))
    report.line(" · ".join(filter(None, meta)), small=True)

    reason = review.get("applicability_reason") or (
        item["reason"].removeprefix("基于原摘要；").removeprefix("适用性：")
        .split("；可借鉴建议（非论文结论）：")[0].removesuffix("；未读全文。")
        .removesuffix("未读全文，不推断方法有效性。"))
    if reason and (not claim or (reason != claim["text"] and item.get("basis") != "fulltext")):
        report.line(reason, "推荐理由")
    if claim:
        report.line(claim["text"], CLAIM_KINDS.get(claim.get("kind"), "论文结论"))
    if not ids or not covered.issuperset(ids):
        suggestions = analysis.get("research_suggestions") or []
        advice = suggestions[0]["text"] if suggestions and claim else review.get("transfer_suggestion")
        if advice and advice != reason:
            report.line(_excerpt(advice), "建议尝试")
    if limit := review.get("condition_differences"):
        report.line(limit, "适用范围", small=True)

    return claim


def _excerpt(text):
    if len(text) <= 160:
        return text
    end = text.rfind("。", 0, 160)
    return text[:end + 1] + "…" if end >= 0 else text[:160] + "…"


def _body(project, event, job, origin):
    date = datetime.fromisoformat(job.get("created_at", now())).astimezone(TZ).date().isoformat()
    trigger = (event.get("basis") or {}).get("trigger_details") or {}
    journal_day = (trigger.get("window") or {}).get("since")
    questions = (event.get("input") or {}).get("research_questions") or []
    numbers = {question["id"]: i for i, question in enumerate(questions, 1)}
    discovery = event.get("discovery") or {}
    papers = {paper["paper_id"]: paper for paper in discovery.get("candidates", [])}
    recommendations = discovery.get("recommendations") or []
    analyses = {analysis["paper_id"]: analysis for analysis in event.get("analyses") or []
                if analysis.get("paper_version") == papers.get(analysis["paper_id"], {}).get("paper_version")}
    errors = {error["paper_id"]: error.get("reason") for error in event.get("errors", [])}
    report = _Digest()
    label = "补跑" if trigger.get("selection") == "dated_catch_up" else "运行"
    report.line(f"ResearchPulse　·　{date} {label}（北京时间）", small=True)
    report.heading(project.get("title") or "自动日报", main=True)
    if journal_day:
        report.line(f"日报日期 {datetime.fromisoformat(journal_day).astimezone(TZ).date().isoformat()}", small=True)
    event_reason = event.get("reason")
    if recommendations:
        reading_count = sum(bool(analyses.get(item["paper_id"], {}).get("claims")) for item in recommendations)
        report.line(f"推荐 {len(recommendations)} 篇 · {reading_count} 篇有深读结果")
        source_gaps = {run.get("source") for run in discovery.get("source_runs", [])
                       if run.get("status") == "failed" or run.get("blocked_articles") or (
                           run.get("error") and not (run.get("source") == "crossref" and
                                                    run["error"].startswith("出版社登记元数据")))}
        if source_gaps:
            report.line(f"有 {len(source_gaps)} 个来源未能完整读取，详情见研究台。", small=True)
    if not recommendations or event.get("status") not in ("completed", "partial"):
        report.line(STATUS.get(event.get("status"), "状态未知"), "本次状态")
    if (event_reason != "discovery_incomplete" or not recommendations) and (reason := REASONS.get(event_reason)):
        report.line(reason)
    if job.get("model_fallback") == "sol_quota_deepseek":
        from .ai_backend import FALLBACK_NOTICE

        report.line(FALLBACK_NOTICE, small=True)

    if questions:
        report.heading("研究问题")
        for i, question in enumerate(questions, 1):
            description = question["description"].removeprefix("研究问题：")
            focus, _, decision = description.partition("；下一步决策（建议）：")
            report.line(focus.split("；所需方法：")[0], f"问题 {i}" if len(questions) > 1 else "")
            if decision:
                report.line(decision, "下一步")

    synthesis = event.get("synthesis") or {}
    insights = synthesis.get("insights") or []
    covered = set()
    paper_numbers = {item["paper_id"]: i for i, item in enumerate(recommendations, 1)}
    if insights:
        report.heading("跨论文综合")
        for insight in insights:
            qid = insight.get("question_id")
            if insight.get("category") == "experiment_proposal":
                covered.add(qid)
            label = SYNTHESIS_KINDS.get(insight.get("category"), "综合结论")
            if len(numbers) > 1 and qid in numbers:
                label += f" · 问题 {numbers[qid]}"
            report.line(insight["text"], label)
            refs = sorted({paper_numbers[ref["paper_id"]] for ref in insight.get("references", [])
                           if ref["paper_id"] in paper_numbers})
            source = "论文 " + "、".join(map(str, refs)) if refs else ""
            note = " · ".join(filter(None, (source, insight.get("conditions_and_limits"))))
            if note:
                report.line(note, small=True)

    for i, item in enumerate(recommendations, 1):
        pid = item["paper_id"]
        paper, analysis = papers.get(pid, {}), analyses.get(pid, {})
        report.heading(f"{i}. {paper.get('title') or pid}")
        claim = _paper_summary(report, item, analysis, errors.get(pid), numbers, covered)
        query = urlencode({"event": event.get("event_id"), "paper": pid})
        reading = f"{origin}/#reading?{query}" if event.get("event_id") else ""
        report.links(_paper_link(paper, analysis, claim), ("深读与证据" if claim else "研究台详情", reading))
    if recommendations and not insights:
        if synthesis.get("status") == "failed":
            report.line(REASONS["synthesis_failed"])
        elif synthesis.get("status") == "no_result":
            report.line("本次没有通过原文核对的跨论文结论。")
        elif reason := REASONS.get(synthesis.get("reason")):
            report.line(reason, small=True)
    if questions and not recommendations and event_reason != "no_results":
        report.line("本次没有可发送的论文推荐或深读结果。")
    if recommendations:
        location = "请在运行 ResearchPulse 的电脑上打开研究台链接。" if origin.startswith("http://localhost:") else ""
        report.line(f"完整引文和图表见研究台，引用前请核对原文。{location}", small=True)
    report.links(("打开本机研究台" if origin.startswith("http://localhost:") else "打开研究台", f"{origin}/#today"))
    return report.parts()


def desktop_report_eligible(job):
    snapshot = job.get("snapshot", {})
    return (snapshot.get("auto_email") and snapshot.get("scheduled_project_daily")
            and job.get("action") == "progress" and job.get("event_id")
            and job.get("status") in ("completed", "partial", "skipped")
            and job.get("reason") not in ("no_update", "no_new_or_updated_journals_in_window"))


def retry_desktop_report(store, account, job_id, profile):
    """Retry one failed SMTP submission using the saved recommendation event."""
    from .research_workspace import project_for

    if not isinstance(job_id, str) or not job_id:
        raise ValueError("请选择一次邮件投递失败的自动日报。")
    try:
        job = store.get("recommendation_job", job_id)
        if job["user_id"] != account["user_id"] or not desktop_report_eligible(job):
            raise PermissionError
        project = project_for(store, account, job["snapshot"]["project_id"])
        if project["owner_id"] != account["user_id"]:
            raise PermissionError
    except (ValueError, PermissionError):
        raise ValueError("找不到该项目可补发的日报。") from None
    try:
        with project_lock(store.root, "project-daily-email:" + job_id):
            rows = store.select("auto_email_delivery", ("status",), key=job_id)
            prior = rows[0]["status"] if rows else None
            if prior == "sent":
                return {"status": "sent"}
            if prior != "failed":
                raise ValueError("只有确认投递失败的邮件可以补发。")
            result = _deliver(store, account, job, profile)
    except WorkflowBusy:
        return {"status": "sending"}
    return {key: result[key] for key in ("status", "reason") if key in result}


def send_daily_report(store, account, job):
    if not job.get("snapshot", {}).get("auto_email"):
        return {"status": "not_requested"}
    from .desktop_models import active_profile

    profile = active_profile()
    if profile is not None and not desktop_report_eligible(job):
        return {"status": "not_requested"}
    key = job["job_id"]
    try:
        with project_lock(store.root, "project-daily-email:" + key):
            return _deliver(store, account, job, profile)
    except WorkflowBusy:
        return {"job_id": key, "status": "sending"}


def _deliver(store, account, job, profile):
    from .recommendation_jobs import automatic_project_enabled

    key = job["job_id"]
    prior = store.select("auto_email_delivery", ("status",), key=key)
    if prior and prior[0]["status"] in ("sent", "unknown"):
        return store.get("auto_email_delivery", key)
    # The delivery lock is ours, so an earlier SMTP attempt stopped without a confirmed outcome.
    if prior and prior[0]["status"] == "sending":
        result = {"job_id": key, "status": "unknown", "reason": "interrupted_delivery", "updated_at": now(),
                  "event_id": job.get("event_id")}
        store.put("auto_email_delivery", key, result)
        return result
    current = accounts.find(store, account["user_id"])
    reason = ("account_unavailable" if not current or current["disabled"] else
              "automation_disabled" if not automatic_project_enabled(store, job) else
              "verified_email_missing" if profile is None and not current.get("verified_email") else None)
    if reason:
        result = {"job_id": key, "status": "skipped", "reason": reason, "updated_at": now()}
        store.put("auto_email_delivery", key, result)
        return result
    try:
        from .research_workspace import project_for

        event = store.get("recommendation_event", job["event_id"])
        project = project_for(store, current, job["snapshot"]["project_id"])
        if (job["user_id"] != current["user_id"] or event["user_id"] != current["user_id"]
                or event["project_id"] != project["project_id"] or project["owner_id"] != current["user_id"]):
            raise PermissionError("Daily email scope mismatch")
        if profile is not None:
            from . import desktop_mail

            if not (project.get("automation") or {}).get("email_enabled"):
                result = {"job_id": key, "status": "skipped", "reason": "email_disabled", "updated_at": now()}
                store.put("auto_email_delivery", key, result)
                return result
            mailer = desktop_mail.mailer(profile)
        else:
            mailer = account_email.SMTPMailer.configured()
        if mailer is None:
            raise RuntimeError("smtp_unconfigured")
        recipient = mailer.sender if profile is not None else current["verified_email"]
        date = datetime.fromisoformat(job.get("created_at", now())).astimezone(TZ).date().isoformat()
        title = " ".join(project["title"].split())
        replay = (job["snapshot"].get("trigger_details") or {}).get("selection") == "dated_catch_up"
        label = "补发日报" if replay else "自动日报"
        subject = f"ResearchPulse {label} · {title} · {date}"
        body, html = _body(project, event, job, mailer.origin)
        store.put("auto_email_delivery", key, {"job_id": key, "status": "sending", "updated_at": now()})
        mailer.send_daily_report(recipient, subject, body, html)
        result = {"job_id": key, "status": "sent", "email": recipient, "sent_at": now(),
                  "event_id": job["event_id"]}
    except account_email.DeliveryUnconfirmed:
        result = {"job_id": key, "status": "unknown", "reason": "interrupted_delivery", "updated_at": now(),
                  "event_id": job.get("event_id")}
    except Exception as exc:  # noqa: BLE001 - record only the exception type at the mail transport boundary
        result = {"job_id": key, "status": "failed", "reason": type(exc).__name__, "updated_at": now(),
                  "event_id": job.get("event_id")}
    store.put("auto_email_delivery", key, result)
    return result


def retry_pending(store):
    results = []
    for row in store.list("auto_email_delivery"):
        if row.get("status") not in ("failed", "sending"):
            continue
        try:
            job = store.get("recommendation_job", row["job_id"])
            account = accounts.find(store, job["user_id"])
            if account and job.get("event_id"):
                results.append(send_daily_report(store, account, job))
        except Exception as exc:  # noqa: BLE001 - one broken delivery must not stop unrelated projects
            results.append({"job_id": row.get("job_id"), "status": "failed", "reason": type(exc).__name__})
    return results

