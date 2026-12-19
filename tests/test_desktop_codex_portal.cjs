const assert = require('node:assert/strict');
const {screenshot, failureScreenshot} = require('./browser_wait.cjs');
const {chromium} = require('playwright');

const screenshotRoot = process.env.NEUROEI_QA_SCREENSHOTS;
const testNow = screenshotRoot ? new Date('2026-12-07T13:15:00Z') : new Date();
const screenshotSizes = [{width:1360,height:900},{width:390,height:800}];

async function captureLayouts(page, name, view) {
    if (!screenshotRoot) return;
    const original = page.viewportSize();
    for (const size of screenshotSizes) {
        await page.setViewportSize(size);
        if (view) await view.scrollIntoViewIfNeeded();
        await screenshot(page, name+'-'+size.width);
    }
    await page.setViewportSize(original);
}

async function checkWorkerStartup(page, url) {
    let ready = false;
    let dailyFailed = false;
    let workspaceReads = 0;
    let submitted = 0;
    const workspacePath = '**/api/research-workspace';
    const jobsPath = '**/api/recommendation-jobs';
    const deliveryPath = '**/api/recommendation-deliveries?view=workbench';
    const stamp = '2026-11-20T01:00:00+00:00';
    const project = {project_id:'startup-project', title:'机械臂操控研究', initialized:false, summary:[],
        journals:[{journal_id:'local-journal', title:'机械臂日报', record_date:'2026-11-20'}]};
    const canceled = {job_id:'stopped-before-restart', action:'project_understanding',
        snapshot:{project_id:project.project_id, analysis_mode:'imported'}, status:'canceled',
        reason:'canceled_by_user', created_at:stamp, started_at:stamp, ended_at:stamp, can_continue_import:true,
        work_observed:{reading_journal_images:{done:42,total:227,document:'机械臂日报'}}};
    const watchSubmissions = request => {
        if (request.method() === 'POST' && new URL(request.url()).pathname === '/api/recommendation-job') submitted++;
    };
    page.on('request', watchSubmissions);
    await page.route(workspacePath, route => {
        workspaceReads++;
        return route.fulfill({json:{projects:[project], feishu_folders_enabled:dailyFailed}});
    });
    const failureStamp = testNow.toISOString();
    const failed = {...canceled, job_id:'daily-failed', snapshot:{...canceled.snapshot, analysis_mode:'daily',
        daily_text_blocks:3},
        status:'failed', reason:'worker_failed', created_at:failureStamp, started_at:failureStamp, ended_at:failureStamp};
    await page.route(jobsPath, route => route.fulfill({json:{jobs:dailyFailed?[failed,canceled]:[canceled], worker:{
        desktop:true, model_configured:true, status:ready?'ready':'starting', understanding_enabled:ready,
        recommendations_enabled:ready, analysis_model:'Fixture model',
    }}}));
    await page.route(deliveryPath, route => route.fulfill({json:{deliveries:dailyFailed?[{
        project_id:project.project_id, status:'awaiting_review', request_id:'imported-delivery',
        received_at:stamp, trigger_details:{selection:'explicit_import'},
    }]:[{
        project_id:project.project_id, status:'awaiting_review', request_id:'daily-delivery', received_at:failureStamp,
        trigger_details:{}, source_refs:{}, request:{research_questions:[
            {id:'q1',description:'研究问题：是否排除视觉线索？；所需方法：'+
                '交叉改变方块放置位置与指令，在关闭抽屉后匹配两组试次的可见场景。比较只看当前画面和可以回看历史的策略，分别记录选格是否正确和开门是否完成。另加一组反转放置位置的试次，检查模型是否借助背景纹理、手臂姿态或抽屉缝隙提前锁定目标。' +
                '；下一步决策（建议）：在等待结束后才给指令，并先用少量配对试次核对画面是否泄露放置位置。'},
            {id:'q2',description:'如何评价动作？'}],queries:[],constraints:{}},
    }]}}));
    try {
        await page.goto(url);
        const generate = page.getByRole('button', {name:'继续上次任务', exact:true});
        await generate.waitFor();
        assert.equal(await generate.isDisabled(), true);
        await page.getByText('机械臂日报已处理 42/227 张图片', {exact:true}).waitFor();
        const preparing = page.getByText('正在准备分析服务，就绪后可开始分析。', {exact:true});
        await preparing.waitFor();
        assert.equal(await page.getByText('项目分析暂不可用，请稍后刷新。', {exact:true}).count(), 0);
        await page.waitForResponse(response => new URL(response.url()).pathname === '/api/recommendation-jobs');
        assert.equal(workspaceReads, 1);
        await page.locator('#project-work').getByRole('button',{name:/研究问题确认/}).click();
        const review = page.locator('#flow-card-dialog');
        const submit = review.getByRole('button',{name:'确认问题并检索',exact:true});
        assert.equal(await submit.isDisabled(),true);
        assert.equal(await review.getByRole('heading',{name:'研究问题确认',exact:true}).count(),1);
        assert.equal(await review.getByRole('heading',{name:'研究问题',exact:true}).count(),0);
        assert.equal(await review.getByText(/机械臂操控研究/).count(),0);
        const firstQuestion = review.locator('.review-questions > li').first();
        assert.equal(await firstQuestion.evaluate(node => getComputedStyle(node).borderTopStyle),'solid');
        assert.equal(await review.getByText('是否排除视觉线索？',{exact:true}).count(),1);
        for (const size of [{width:1360,height:900},{width:390,height:580}]) {
            await page.setViewportSize(size);
            const panel = await review.boundingBox(), button = await submit.boundingBox();
            assert(button.y + button.height <= panel.y + panel.height, 'Confirm button hidden below the dialog');
            await screenshot(page, 'research-questions-'+size.width);
        }
        await page.setViewportSize({width:1280,height:720});
        const unchecked = review.locator('#daily-delivery-q2');
        await unchecked.uncheck();
        await review.getByText('1 / 2 条纳入本次检索',{exact:true}).waitFor();
        ready = true;
        await page.waitForFunction(()=>!document.querySelector('#flow-card-dialog [data-action="progress"]')?.disabled);
        assert.equal(await unchecked.isChecked(),false);
        await review.getByRole('button',{name:'关闭',exact:true}).click();
        await page.waitForFunction(() => {
            const button = document.querySelector('button[data-action="project_understanding"][data-analysis-mode="imported"]');
            return button && !button.disabled;
        }, null, {timeout:12000});
        await preparing.waitFor({state:'detached'});
        await generate.click();
        const confirm = page.locator('#paid-action-confirm');
        await confirm.getByText(/本次首选 Fixture model/).waitFor();
        await confirm.press('Escape');
        assert.equal(submitted, 0);
        await page.locator('#project').selectOption('');
        await page.locator('#todayDeliveries').getByText(/机械臂操控研究.*分析于/).waitFor();
        await page.locator('#project').selectOption(project.project_id);
        dailyFailed = true;
        project.initialized = true;
        project.feishu = {url:'https://example.feishu.cn/drive/folder/journals'};
        await page.reload();
        await page.locator('#project-work').getByText(/运行失败 · 本机后台遇到异常/).waitFor();
        await page.locator('#project-work').getByText(/手动检查 · 运行于 .* · 检查 .* · 纳入 3 个正文片段/).waitFor();
        const selectTip = page.getByText('已纳入项目背景的日报，首次请手动选择段落。',{exact:true});
        await selectTip.waitFor();
        assert.equal(await page.getByText(/待确认问题来自/).count(), 0);
        assert.equal(await page.getByText('本次日报分析失败，尚未开始检索。',{exact:true}).count(),0);
        await captureLayouts(page, 'daily-labels', selectTip);
        assert.equal(await page.getByRole('button', {name:/研究问题确认/}).count(), 0);
    } finally {
        page.off('request', watchSubmissions);
        await page.unroute(workspacePath);
        await page.unroute(jobsPath);
        await page.unroute(deliveryPath);
    }
}

async function checkProgressUpdates(page) {
    let historyReads = 0;
    const watchHistory = request => {
        if (new URL(request.url()).pathname === '/api/recommendation-events') historyReads++;
    };
    page.on('request', watchHistory);
    const jobsPath = '**/api/recommendation-jobs';
    const workspacePath = '**/api/research-workspace';
    const project = {project_id:'progress-project', title:'机械臂操控研究', initialized:true, summary:[],
        feishu:{url:'https://example.feishu.cn/drive/folder/journals'}, journals:[]};
    const stamp = testNow.toISOString();
    const job = {job_id:'manual-progress', action:'project_understanding', status:'processing', reason:null,
        snapshot:{project_id:project.project_id, analysis_mode:'manual'}, created_at:stamp, started_at:stamp,
        progress:{stage:'reading_journals', elapsed_minutes:0}};
    await page.route(workspacePath, route => route.fulfill({json:{projects:[project], feishu_folders_enabled:true}}));
    await page.route(jobsPath, route => route.fulfill({json:{jobs:[job], worker:{
        desktop:true, model_configured:true, status:'ready', understanding_enabled:true, recommendations_enabled:true,
    }}}));
    try {
        await page.reload();
        await page.locator('#project').selectOption(project.project_id);
        const component = page.locator('[data-job-progress="manual-progress"]');
        const track = component.getByRole('progressbar');
        await track.waitFor();
        assert.equal(await component.getAttribute('data-state'), 'running');
        assert.equal(await track.getAttribute('aria-valuenow'), null);
        await track.evaluate(element => { element.dataset.originalTrack = 'yes'; });
        job.progress = {stage:'reading_journal_images', done:42, total:227, elapsed_minutes:2,
            document:'机械臂日报', reused:21};
        await component.getByText('已处理 42 / 227 张图片', {exact:true}).waitFor();
        assert.equal(await component.getAttribute('data-state'), 'counted');
        assert.equal(await track.getAttribute('data-original-track'), 'yes');
        assert.equal(historyReads, 1);
        assert.equal(await track.getAttribute('aria-valuenow'), '18.5');
        assert.equal(await track.getAttribute('aria-valuetext'), '已处理 42 / 227 张图片');
        assert.equal(await track.evaluate(element => getComputedStyle(element, '::before').transitionProperty), 'width');
        await component.getByText(/机械臂日报 · 已复用缓存 21 张 · 已运行 2 分钟/).waitFor();
        await captureLayouts(page, 'task-progress', component);
        job.status = 'completed';
        job.reason = 'updated_without_actionable_need';
        delete job.progress;
        await page.locator('#project-work').getByText(/所选段落已分析，未生成可用于检索的研究问题/).waitFor();
        await component.waitFor({state:'detached'});
        assert.equal(historyReads, 2);
    } finally {
        page.off('request', watchHistory);
        await page.unroute(workspacePath);
        await page.unroute(jobsPath);
    }
}

async function checkQuestionOverview(page) {
    const workspacePath = '**/api/research-workspace';
    const eventsPath = '**/api/recommendation-events?view=workbench';
    const readingPath = '**/api/recommendation-reading?**';
    const project = {project_id:'question-overview', title:'机械臂操控研究', initialized:true, summary:[], journals:[]};
    const paper = {paper_id:'arxiv:2611.01234', paper_version:'v1', versions:['v1'], title:'Paired hidden-state controls',
        authors:['Lin Chen','Maya Patel'], arxiv_id:'2611.01234', published_at:'2026-11-18',
        doi:'10.8888/demo', abstract:'We compare matched observations in two settings.',
        fulltext_links:['https://arxiv.org/pdf/2611.01234v1']};
    const abstractOnly = {paper_id:'arxiv:2611.01235', paper_version:'v1', title:'Scoring delayed commands', authors:[],
        abstract:'A counterfactual selection <test> with a delayed instruction.'};
    const recommendation = {paper_id:paper.paper_id, question_ids:['state','camera'], basis:'fulltext', reason:'按配对场景测试',
        applicability_review:{applicability:'direct'}},
        scoreRecommendation = {paper_id:abstractOnly.paper_id, question_ids:['scoring'], basis:'abstract',
            reason:'基于原摘要；可单独记录选格正确率；未读全文。',
            applicability_review:{applicability:'reference',coverage:'complementary',decision:'分别评估选格和动作完成',
                condition_differences:'原文只验证了首次选格，未检验后续动作。'},
            matched_evidence:[{scope:'abstract',text:'We score the first selection.'}]};
    const input = {research_questions:[
        {id:'state', description:'怎样排除当前画面泄露放置位置？'},
        {id:'camera', description:'遮挡后能否推断相机姿态？'},
        {id:'scoring', description:'怎样分别评价选格与动作完成？'},
        {id:'unmatched', description:'多长的等待时间最合适？'}
    ]};
    const analysis = {paper_id:paper.paper_id, status:'partial', methods:['c1'], findings:['c3'], limitations:['c2'],
        relevance_to_questions:{state:['c1','c2'],camera:['c3']}, reading_scope:{fulltext_acquisition:'available',
            scan_ocr_coverage:{pages:19,transcribed:19},scan_visual_coverage:{pages:19,reviewed:3},parser:{scan_fallback:true}},
        warnings:['semantic_review_unavailable'],
        rejected_claims:[{claim_id:'excluded'}],
        claims:[
            {claim_id:'c1', kind:'paper_conclusion', text:'论文匹配了动作前的观测。', supports:[{evidence_id:'e1',quote:'We match the pre-action observation.'}]},
            {claim_id:'c2', kind:'paper_conclusion', text:'实验只覆盖两种放置位置。', supports:[{evidence_id:'e2',quote:'Only two placements were evaluated.'}]},
            {claim_id:'c3', kind:'author_interpretation', text:'作者推测背景仍可提示相机姿态。', supports:[
                {evidence_id:'e3',quote:'We suspect the background still reveals the camera pose.'}]}
        ],
        evidence:[
            {evidence_id:'e1', paper_id:paper.paper_id, paper_version:'v1', provenance:[{page_no:3}]},
            {evidence_id:'e2', paper_id:paper.paper_id, paper_version:'v1', provenance:[{page_no:4}]},
            {evidence_id:'e3', paper_id:paper.paper_id, paper_version:'v1', provenance:[{page_no:5},{page_no:6}]}
        ],
        research_suggestions:[{claim_ids:['c1'],text:'匹配关门后的画面，再交换方块放置位置。',why:'可控制当前画面的可见线索。'}]
    };
    const stamp = testNow;
    const today = new Intl.DateTimeFormat('sv-SE',{timeZone:'Asia/Shanghai',dateStyle:'short'}).format(stamp);
    const event = {event_id:'overview-event', project_id:project.project_id, mode:'progress', date:today,
        created_at:stamp.toISOString(), status:'partial', input, errors:[],
        discovery:{recommendations:[recommendation,scoreRecommendation], candidates:[paper,abstractOnly]},
        synthesis:{status:'partial',insights:[{question_id:'state',category:'experiment_proposal',text:'先做配对观察对照。',
            conditions_and_limits:'仅适用于当前观察范围。',references:[{paper_id:paper.paper_id,paper_version:'v1',
                evidence:[{quote:'We match the pre-action observation.',pages:[3]}]}]}]},
        analyses:[analysis,{...analysis,paper_id:abstractOnly.paper_id,status:'unavailable',claims:[],evidence:[],
            methods:[],findings:[],limitations:[],warnings:[],research_suggestions:[],rejected_claims:[],reading_scope:{fulltext_acquisition:'unsupported'}}]};
    await page.route(workspacePath, route => route.fulfill({json:{projects:[project], feishu_folders_enabled:true,
        feishu_connection:{connected:project.desktop_daily?.wait?.reason !== 'authorization'}}}));
    const saved = [event];
    await page.route(eventsPath, route => route.fulfill({json:{events:saved}}));
    await page.route(readingPath, route => route.fulfill({json:{paper, recommendation, analysis, input, feedback:[],
        can_submit:true, context:{event_id:event.event_id, date:today, mode:event.mode, paper_version:'v1', snapshot_version:'one'}}}));
    const originalSize = page.viewportSize();
    try {
        await page.setViewportSize({width:390,height:800});
        await page.reload();
        await page.locator('#project').selectOption(project.project_id);
        await page.locator('#project-work').getByRole('button',{name:/今日推荐与深读/}).click();
        const dialog = page.locator('#flow-card-dialog');
        const overview = dialog.locator('.question-overview');
        await dialog.getByText('推荐 2 篇 · 1 篇有深读结果',{exact:true}).waitFor();
        await dialog.getByText('1 篇未取得可核实的全文',{exact:true}).waitFor();
        await dialog.getByText('有 1 条综合结果可查论文依据。',{exact:true}).waitFor();
        assert.equal(await dialog.getByText('跨论文综合未完成',{exact:false}).count(),0);
        const carousel = dialog.getByRole('region',{name:'推荐论文',exact:true});
        assert.equal(await carousel.getByText(paper.title,{exact:false}).filter({visible:true}).count(),1);
        await carousel.getByRole('button',{name:'下一篇',exact:true}).click();
        await carousel.getByRole('heading',{name:abstractOnly.title,exact:true}).waitFor();
        const abstractCard = carousel.locator('.paper-card').filter({visible:true});
        await abstractCard.getByText('补充对照 · 条件有差异',{exact:true}).waitFor();
        await abstractCard.getByText(/原文只验证了首次选格/).first().waitFor();
        await captureLayouts(page, 'complementary-evidence', abstractCard);
        assert.equal(await abstractCard.getByRole('link',{name:'查看论文详情'}).count(),1);
        await abstractCard.getByText('论文原摘要',{exact:true}).click();
        await abstractCard.getByText(abstractOnly.abstract,{exact:true}).waitFor();
        assert.equal(await abstractCard.getByRole('link',{name:/打开 PDF/}).count(),0);
        assert.equal(await abstractCard.locator('.paper-facts').count(),0);
        const quote = abstractCard.getByText('推荐依据原文',{exact:true});
        await quote.click();
        await abstractCard.getByText('We score the first selection.',{exact:true}).waitFor();
        await carousel.getByText('可单独记录选格正确率',{exact:true}).waitFor();
        await carousel.getByText('第 2 / 2 篇',{exact:true}).waitFor();
        await carousel.getByRole('button',{name:'上一篇',exact:true}).click();
        await carousel.getByRole('heading',{name:paper.title,exact:true}).waitFor();
        const facts = carousel.locator('.paper-facts').filter({visible:true});
        await facts.getByText('Lin Chen、Maya Patel',{exact:true}).waitFor();
        await facts.getByText('2026-11-18',{exact:true}).waitFor();
        await facts.getByText('arXiv · 预印本',{exact:true}).waitFor();
        assert.equal(await facts.getByRole('link',{name:paper.doi}).getAttribute('href'),'https://doi.org/'+paper.doi);
        await carousel.getByText('直接相关',{exact:true}).waitFor();
        assert.equal(await carousel.getByRole('link',{name:/打开 PDF/}).getAttribute('href'),paper.fulltext_links[0]);
        assert.equal(await facts.getByText(/期刊影响因子|仅日期/).count(),0);
        await captureLayouts(page, 'paper-recommendation', carousel.locator('.paper-recommendation').filter({visible:true}));
        await carousel.getByText('查看研究问题与建议',{exact:true}).first().click();
        await carousel.getByText('匹配关门后的画面，再交换方块放置位置。',{exact:true}).waitFor();
        const state = overview.locator('[data-decision-question="state"]');
        const scoring = overview.locator('[data-decision-question="scoring"]');
        await overview.getByRole('heading',{name:'按研究问题看推荐'}).waitFor();
        await state.getByText('匹配关门后的画面，再交换方块放置位置。',{exact:true}).waitFor();
        await state.getByText('实验只覆盖两种放置位置。',{exact:true}).waitFor();
        assert.equal(await state.getByText(abstractOnly.title,{exact:true}).count(),0);
        await state.getByText('论文匹配了动作前的观测。',{exact:true}).waitFor();
        assert.equal(await state.getByText(/相机姿态/).count(),0);
        const camera = overview.locator('[data-decision-question="camera"]');
        await camera.locator('summary').first().click();
        await camera.getByText('作者解释',{exact:true}).waitFor();
        await camera.getByText('作者推测背景仍可提示相机姿态。',{exact:true}).waitFor();
        assert.equal(await camera.getByText(/交换方块放置位置/).count(),0);
        await camera.getByText('查看深读原文依据',{exact:true}).click();
        assert.equal(await camera.getByRole('link',{name:'打开原文第 5 页'}).getAttribute('href'),paper.fulltext_links[0]+'#page=5');
        assert.equal(await camera.getByRole('link',{name:'打开原文第 6 页'}).getAttribute('href'),paper.fulltext_links[0]+'#page=6');
        await state.getByText('查看深读原文依据',{exact:true}).click();
        const original = state.getByRole('link',{name:'打开原文第 3 页'});
        assert.equal(await original.getAttribute('href'),'https://arxiv.org/pdf/2611.01234v1#page=3');
        await scoring.getByText(/怎样分别评价选格与动作完成/).click();
        await scoring.getByText('初选范围 · 论文摘要',{exact:true}).waitFor();
        await scoring.getByText('尚无可核对的实验建议。',{exact:true}).waitFor();
        assert.equal(await scoring.getByRole('link',{name:'查看论文详情'}).count(),1);
        assert.equal(await scoring.getByText('查看深读原文依据',{exact:true}).count(),0);
        assert.equal(await dialog.evaluate(el=>el.scrollWidth <= el.clientWidth),true);
        const synthesis = dialog.locator('.paper-card').filter({hasText:'这些论文能帮助决定什么'});
        await synthesis.getByText('怎样排除当前画面泄露放置位置？',{exact:true}).waitFor();
        await synthesis.getByText('查看论文依据',{exact:true}).click();
        assert.equal(await synthesis.getByRole('link',{name:'打开原文第 3 页'}).getAttribute('href'),paper.fulltext_links[0]+'#page=3');
        await captureLayouts(page,'research-decision',synthesis);
        await camera.getByRole('link',{name:'打开论文深读'}).click();
        await page.getByRole('heading',{name:'与本项目有关的结论与建议'}).waitFor();
        const firstQuestion = page.locator('.reading-identity [data-decision-question]').first();
        assert.equal(await firstQuestion.getAttribute('data-decision-question'),'camera');
        await firstQuestion.getByText('作者推测背景仍可提示相机姿态。',{exact:true}).waitFor();
        await page.getByRole('button',{name:'← 返回来源页面'}).click();
        await state.getByRole('link',{name:'打开论文深读'}).click();
        await firstQuestion.getByText('论文匹配了动作前的观测。',{exact:true}).waitFor();
        const reading = page.locator('.deep-reading-body');
        assert.equal(await page.locator('.reading-toolbar').getByRole('link',{name:/打开 PDF/}).getAttribute('href'),paper.fulltext_links[0]);
        await page.locator('.reading-identity').getByText('论文原摘要',{exact:true}).click();
        await page.locator('.reading-identity').getByText(paper.abstract,{exact:true}).waitFor();
        const result = reading.getByText('已取得全文 · 有 3 条结论可查原文',{exact:true});
        await result.waitFor();
        await reading.getByText('引文已校验，结论与原文的一致性仍待复核。',{exact:true}).waitFor();
        const interpretation = reading.locator('[data-reading-claim="c3"]');
        await interpretation.getByText('作者解释',{exact:true}).waitFor();
        await interpretation.getByRole('button',{name:'查看对应原文'}).click();
        await reading.locator('[data-claim-id="c3"]:focus').waitFor();
        assert.equal(await reading.getByRole('link',{name:'打开原文第 5 页'}).getAttribute('href'),paper.fulltext_links[0]+'#page=5');
        await reading.locator('[data-reading-jump="evidence"]').click();
        await reading.locator('.reading-evidence h4:focus').waitFor();
        await reading.locator('[data-reading-jump="back"]').click();
        await reading.locator('[data-reading-jump="evidence"]:focus').waitFor();
        const excluded = reading.getByText('1 条候选结论未通过原文或实验条件核对，未纳入结果。',{exact:true});
        assert.equal(await excluded.isVisible(),false);
        await reading.getByText('查看核对记录',{exact:true}).click();
        await excluded.waitFor();
        await captureLayouts(page, 'deep-reading', page.locator('.reading-identity .paper-recommendation'));
        const coverage = reading.locator('.scan-coverage');
        await coverage.waitFor();
        assert.equal(await coverage.innerText(),'扫描件共 19 页，OCR 提取了 19 页文字，模型查看了 3 页原图。实验结果须核对原图。');
        await captureLayouts(page, 'scan-coverage', coverage);
        await page.getByRole('button',{name:'← 返回来源页面'}).click();
        await overview.getByRole('heading',{name:'按研究问题看推荐'}).waitFor();
        await original.waitFor();
        await dialog.getByRole('button',{name:'关闭',exact:true}).click();
        event.date = '2026-10-30';
        event.created_at = '2026-10-30T04:00:00Z';
        await page.reload();
        await page.locator('#project').selectOption(project.project_id);
        const previous = page.locator('#project-work').getByRole('button',{name:/上次推荐与深读.*2026-10-30/});
        await previous.click();
        await dialog.getByRole('heading',{name:'上次推荐与深读',exact:true}).waitFor();
        await dialog.getByRole('button',{name:'关闭',exact:true}).click();
        project.automation = {daily_enabled:true,email_enabled:true};
        project.feishu = {url:'https://example.feishu.cn/drive/folder/journals'};
        project.desktop_daily = {status:'ready',
            last_check:{at:'2026-11-01T05:00:00+08:00',reason:'updated_without_actionable_need',status:'completed'},
            email:{at:'2026-10-30T05:00:00+08:00',sent_at:'2026-10-30T01:15:00Z',status:'sent',event_id:event.event_id}};
        for (let i=0;i<7;i++) saved.unshift({event_id:'recent-'+i, mode:'progress', status:'skipped',
            date:'2026-10-31', reason:'no_update', project_id:project.project_id, input:{}, analyses:[]});
        saved[0].input = {journal_input:{deferred:true,records:[{source_id:'sample', record_date:'2026-10-30'}]}};
        event.discovery.candidates.push({paper_id:'extra',title:'Extra comparison'});
        event.discovery.recommendations.push({paper_id:'extra',basis:'abstract',question_ids:['scoring'],
            applicability_review:{applicability:'reference'},reason:'仅供参考'});
        await page.route('**/api/recommendation-events?journal=recent-6&index=0', route =>
            route.fulfill({json:{blocks:[{text:'原始日报片段',block_id:'line1'}]}}), {times:1});
        await page.reload();
        await page.locator('#project').selectOption(project.project_id);
        const daily = page.locator('[aria-label="本机自动检测状态"]');
        await daily.getByText(/本次未生成邮件/).waitFor();
        await daily.getByText(/上次邮件记录.*09:15/).waitFor();
        const dailyStatus = project.desktop_daily;
        dailyStatus.wait = {day:today,reason:'network',attempts:2,retry_at:new Date(stamp.getTime()+300000).toISOString()};
        dailyStatus.failed_days = 3;
        dailyStatus.last_check = {at:today+'T05:00:00+08:00',started_at:today+'T10:14:00+08:00',
            status:'failed',reason:'source_failed',folder_error:'无法连接飞书。'};
        await page.reload();
        const alert = daily.getByRole('status');
        await alert.filter({hasText:/连续 3 天失败.*等待网络或代理就绪.*已尝试 2 次.*自动重试/}).waitFor();
        await daily.getByText(/今日自动检查.*10:14.*原计划.*05:00/).waitFor();
        assert.equal(await daily.getByText(/重新授权/).count(),0);
        await captureLayouts(page, 'daily-network-retry', daily);
        await page.locator('#project').selectOption('');
        await page.locator('#project-work').getByText(/连续 3 天失败.*等待网络或代理就绪/).waitFor();
        dailyStatus.wait = {day:today,reason:'authorization',attempts:1,retry_at:null};
        dailyStatus.last_check = null;
        dailyStatus.failed_days = 0;
        dailyStatus.email.sent_at = '2026-11-01T01:15:00Z';
        await page.reload();
        await page.locator('#project').selectOption(project.project_id);
        await daily.getByRole('button',{name:'重新授权飞书'}).waitFor();
        await daily.getByText(/暂停重试/).waitFor();
        await daily.getByText(/上次邮件记录.*11-01 09:15.*10-30 计划/).waitFor();
        await captureLayouts(page, 'daily-authorization', daily);
        await daily.getByRole('link',{name:'查看上次报告'}).click();
        await page.locator('[data-event-key^="overview-event:"] h2:focus').waitFor();
        const archive = page.locator('[data-event-key^="recent-6:"]');
        await archive.getByText('本次运行详情', {exact:true}).click();
        await archive.locator('[data-journal-event] summary').click();
        await archive.getByText('原始日报片段', {exact:false}).first().waitFor();
        for (const term of ['Maya Patel','怎样排除当前画面','实验只覆盖两种','先做配对观察','https://doi.org/10.8888/DEMO']) {
            await page.locator('#query').fill(term);
            await page.getByText('共 1 条结果 · 当前显示 1 条',{exact:true}).waitFor();
        }
        await page.locator('#query').fill('counterfactual');
        const matched = page.locator('#rows [data-paper-carousel]');
        await matched.getByRole('heading',{name:abstractOnly.title,exact:true}).waitFor();
        const jump=matched.getByLabel('跳到第几篇');
        assert.equal(await jump.inputValue(),'1');
        await jump.selectOption({value:'2'});
        await page.locator('#mode').selectOption('progress');
        assert.equal(await jump.inputValue(),'2');
        await matched.getByText('方法借鉴 · 条件有差异',{exact:true}).waitFor();
        assert.equal(await matched.evaluate(el=>el.scrollWidth<=el.clientWidth),true);
        await page.locator('#clear-filters').click();
        await page.locator('#query').fill('counterfactual');
        assert.equal(await jump.inputValue(),'1');
        await page.locator('#clear-filters').click();
        event.discovery.candidates.pop();
        event.discovery.recommendations.pop();
        await page.getByText('共 8 条结果 · 当前显示 6 条',{exact:true}).waitFor();
        await page.locator('nav [data-page="today"]').click();
        saved.splice(0,7);
        event.status = 'failed';
        event.reason = 'interrupted';
        event.analyses = [];
        event.errors = [];
        await page.reload();
        await page.locator('#project').selectOption(project.project_id);
        await previous.click();
        await dialog.getByRole('button',{name:'补读未完成论文',exact:true}).waitFor();
        await dialog.getByRole('button',{name:'关闭',exact:true}).click();
    } finally {
        await page.setViewportSize(originalSize);
        await page.unroute(workspacePath);
        await page.unroute(eventsPath);
        await page.unroute(readingPath);
    }
}

async function checkWorkbenchBrand(page) {
    const original = page.viewportSize();
    try {
        const brand = page.locator('.brand strong');
        for (const width of [320,390,701,768,881,1024,1080,1280,1440]) {
            await page.setViewportSize({width,height:820});
            assert.equal(await brand.evaluate(el=>{
                const range = document.createRange();
                range.selectNodeContents(el);
                return range.getClientRects().length;
            }), 1, 'brand wraps at '+width+'px');
            const fits = await brand.evaluate(el=>el.getBoundingClientRect().right <=
                el.closest('.sidebar').getBoundingClientRect().right+1);
            assert(fits, 'brand clips at '+width+'px');
        }
        await page.setViewportSize({width:320,height:820});
        for (const action of [page.getByRole('link',{name:'模型设置',exact:true}).first(),
            page.getByRole('link',{name:'邮件设置',exact:true}).first(),
            page.getByRole('button',{name:'锁定研究台',exact:true})]) {
            await action.waitFor();
            const {label, lines, fits} = await action.evaluate(el=>{
                const range = document.createRange();
                range.selectNodeContents(el);
                const rect = el.getBoundingClientRect();
                return {label:el.textContent.trim(), lines:range.getClientRects().length,
                    fits:rect.left>=0 && rect.right<=innerWidth};
            });
            assert.equal(lines, 1, `${label} wraps at 320px`);
            assert(fits, `${label} clips at 320px`);
        }
        await page.getByText('从下方入口分析日报、核对研究问题和深读论文',{exact:true}).waitFor({state:'detached'});
    } finally {
        await page.setViewportSize(original);
    }
}

async function captureNavigation(page) {
    if (!screenshotRoot) return;
    const original = page.viewportSize();
    const originalAnimate = await page.evaluateHandle(() => Element.prototype.animate);
    await page.evaluate(animate => {
        Element.prototype.animate = function (...args) {
            const animation = animate.apply(this, args);
            if (this.id === 'content') {
                animation.pause();
                animation.currentTime = 0;
            }
            return animation;
        };
    }, originalAnimate);
    for (const size of screenshotSizes) {
        await page.setViewportSize(size);
        await page.locator('nav [data-page="history"]').click();
        await page.getByRole('heading', {name:'历史推送',exact:true}).waitFor();
        const duration = await page.locator('#content').evaluate(node =>
            node.getAnimations().map(animation => animation.effect.getTiming().duration));
        await screenshot(page, 'navigation-first-frame-'+size.width);
        await page.locator('#content').evaluate(node => node.getAnimations().forEach(animation => animation.finish()));
        assert.deepEqual(duration, []);
        await page.locator('nav [data-page="today"]').click();
        await page.getByRole('heading', {name:'今日推荐',exact:true}).waitFor();
        await page.locator('#content').evaluate(node => node.getAnimations().forEach(animation => animation.finish()));
    }
    await page.evaluate(animate => { Element.prototype.animate = animate; }, originalAnimate);
    await originalAnimate.dispose();
    await page.setViewportSize(original);
}

async function checkScopedSourceSettings(page) {
    const workspacePath = '**/api/research-workspace';
    const directionsPath = '**/api/directions';
    const scopesPath = '**/api/literature-preferences*';
    const project = {project_id:'source-scope-project', title:'机器人学习', initialized:true, summary:[], journals:[]};
    const direction = {direction_id:'source-scope-direction', title:'机器人模仿学习', project_id:project.project_id,
        enabled:true, questions:['如何评估？'], public_queries:['evaluation']};
    const settings = () => ({builtins:[{id:'arxiv',name:'arXiv',enabled:true}], sources:[
        {id:'global-id',kind:'journal',name:'共享期刊',enabled:true,inherited:true},
    ]});
    const configured = {project:settings(),direction:settings()};
    const ids = {project:project.project_id,direction:direction.direction_id};
    await page.route(workspacePath, route => route.fulfill({json:{projects:[project]}}));
    await page.route(directionsPath, route => route.fulfill({json:{directions:[direction]}}));
    await page.route(scopesPath, route => {
        const request=route.request();
        const body=request.method()==='POST'
            ?request.postDataJSON():Object.fromEntries(new URL(request.url()).searchParams);
        assert.equal(body.scope_id,ids[body.scope_type]);
        const data=configured[body.scope_type];
        if (body.source_id) {
            [...data.builtins,...data.sources].find(row=>row.id===body.source_id).enabled=body.enabled;
        } else if (body.kind==='preprint') {
            assert.equal(body.identifier,'');
            assert.equal(body.name,'BIORXIV');
            data.sources.push({id:'added-preprint',kind:body.kind,name:'bioRxiv',enabled:true,inherited:false,
                verification:{provider:'OpenAlex',title:'预印本样本',venue:'bioRxiv',url:'https://doi.org/10.1101/example'}});
        } else if (body.kind) {
            assert.equal(body.kind,'wechat');
            assert.equal(body.identifier,'https://mp.weixin.qq.com/s/browsefixture');
            data.sources.push({id:'added-wechat',kind:'wechat',name:body.name,enabled:true,inherited:false,
                verification:{title:'公开样本',url:body.identifier}});
        } else if (body.remove_source_id) {
            data.sources=data.sources.filter(row=>row.id!==body.remove_source_id);
        } else if (body.verify_source_id) {
            assert.equal(body.verify_source_id,'added-wechat');
        }
        return route.fulfill({json:data});
    });
    const dialog=page.getByRole('dialog',{name:/文献来源/});
    const close=()=>dialog.getByRole('button',{name:'关闭',exact:true}).click();
    try {
        await page.goto(new URL('/?acceptance=scope-sources#today',page.url()).href);
        await page.locator('#project').selectOption(project.project_id);
        await page.getByText('项目设置',{exact:true}).click();
        await page.getByRole('button',{name:'管理文献来源',exact:true}).click();
        const arxiv=dialog.getByRole('checkbox',{name:'arXiv',exact:true});
        await arxiv.uncheck();
        await dialog.getByText('已保存来源选择。',{exact:true}).waitFor();
        assert.equal(await arxiv.isChecked(),false);
        assert.equal(await dialog.getByRole('button',{name:'移除 共享期刊'}).count(),0);
        await dialog.getByRole('checkbox',{name:'共享期刊',exact:true}).uncheck();
        await dialog.getByText('已保存来源选择。',{exact:true}).waitFor();
        const form=dialog.locator('#scoped-literature-source-form');
        const issn=form.getByLabel('ISSN（选填）');
        await issn.fill('0036-8075');
        await form.getByLabel('类型').selectOption('preprint');
        assert.equal(await issn.isVisible(),false);
        await form.getByLabel('名称',{exact:true}).fill('BIORXIV');
        await form.getByRole('button',{name:'验证并添加'}).click();
        await dialog.getByRole('link',{name:'预印本样本'}).waitFor();
        await dialog.getByText(/已核对样本文献信息 · OpenAlex · bioRxiv/).waitFor();
        assert.equal(await dialog.getByRole('checkbox',{name:'bioRxiv',exact:true}).isChecked(),true);
        await form.getByLabel('类型').selectOption('wechat');
        await form.getByLabel('名称',{exact:true}).fill('验收公众号');
        await form.getByLabel('公开文章链接（选填）').fill('https://mp.weixin.qq.com/s/browsefixture');
        await form.getByRole('button',{name:'验证并添加'}).click();
        await dialog.getByRole('link',{name:'公开样本'}).waitFor();
        await dialog.getByRole('button',{name:'验证 验收公众号'}).click();
        await dialog.getByText('已重新验证来源。',{exact:true}).waitFor();
        const filter=dialog.getByRole('searchbox',{name:'筛选来源'});
        await filter.fill('公众号');
        assert.equal(await arxiv.count(),0);
        await dialog.getByRole('checkbox',{name:'验收公众号'}).waitFor();
        await close();
        await page.getByRole('button',{name:'关注方向',exact:true}).click();
        await page.getByText('方向设置',{exact:true}).click();
        await page.getByRole('button',{name:'管理文献来源',exact:true}).click();
        await arxiv.waitFor();
        assert.equal(await arxiv.isChecked(),true);
        assert.equal(await dialog.getByRole('checkbox',{name:'验收公众号'}).count(),0);
        await close();
        await page.getByRole('button',{name:'今日推荐',exact:true}).click();
        const manage=page.getByRole('button',{name:'管理文献来源',exact:true});
        if (!await manage.isVisible()) await page.getByText('项目设置',{exact:true}).click();
        await manage.click();
        assert.equal(await arxiv.isChecked(),false);
        await dialog.getByRole('button',{name:'移除 验收公众号'}).click();
        await dialog.getByText('已移除来源。',{exact:true}).waitFor();
        assert.equal(await dialog.getByRole('checkbox',{name:'验收公众号'}).count(),0);
        await close();
    } finally {
        await page.unroute(workspacePath);
        await page.unroute(directionsPath);
        await page.unroute(scopesPath);
    }
}

async function run() {
    const browser = await chromium.launch({channel:process.env.NEUROEI_BROWSER_CHANNEL || 'msedge'});
    let page;
    try {
        page = await browser.newPage();
        const pageErrors = [];
        page.on('pageerror', error => pageErrors.push(error.message));
        if (screenshotRoot) await page.clock.setFixedTime(testNow);
        await page.route('**/api/desktop/codex/models', route => route.fulfill({
            json: {installed:true, signed_in:false, models:[]}
        }), {times:1});
        await checkWorkerStartup(page, process.argv[2]);
        await checkWorkbenchBrand(page);
        await checkProgressUpdates(page);
        await checkQuestionOverview(page);
        await captureNavigation(page);
        await checkScopedSourceSettings(page);
        await page.goto(new URL('/#sources', page.url()).href);
        await page.getByRole('heading', {name:'文献推荐设置'}).waitFor();
        const limit = page.getByRole('spinbutton', {name:'每次推荐上限'});
        assert.equal(await limit.inputValue(), '5');
        await limit.fill('9');
        await page.getByRole('button', {name:'保存篇数'}).click();
        await page.getByText('推荐上限已保存。', {exact:true}).waitFor();
        const sourceForm = page.locator('#literature-source-form');
        await sourceForm.getByLabel('类型').selectOption('conference');
        await sourceForm.getByLabel('名称', {exact:true}).fill('Robotics Fixture');
        await sourceForm.getByLabel('会议简称（选填）').fill('RFX');
        await sourceForm.getByRole('button', {name:'验证并添加'}).click();
        await page.getByText('验证通过，已添加来源。', {exact:true}).waitFor();
        await page.getByRole('link', {name:'Verified robotics sample'}).waitFor();
        await page.reload();
        await page.getByRole('button', {name:'移除 Robotics Fixture'}).waitFor();
        assert.equal(await limit.inputValue(), '9');
        await page.getByRole('button', {name:'验证 Robotics Fixture'}).click();
        await page.getByText('已重新验证来源。', {exact:true}).waitFor();
        await sourceForm.getByLabel('名称', {exact:true}).fill('Unknown fixture');
        await sourceForm.getByRole('button', {name:'验证并添加'}).click();
        await page.getByText('Crossref 没有返回匹配论文。', {exact:true}).waitFor();
        assert.equal(await page.getByRole('button', {name:'移除 Unknown fixture'}).count(), 0);
        await page.getByRole('button', {name:'移除 Robotics Fixture'}).click();
        await page.getByText('已移除来源。', {exact:true}).waitFor();
        await page.getByRole('link', {name:'模型设置', exact:true}).click();
        await page.getByText(/研究台后台仍在使用旧版/).waitFor();
        await page.getByRole('button', {name:'刷新模型列表', exact:true}).click();
        await page.getByText('请在 Codex 打开的官方浏览器页面登录。', {exact:true}).waitFor();
        await page.getByRole('button', {name:'登录 Codex', exact:true}).click();
        await page.getByText('请在 OpenAI 页面完成登录。', {exact:true}).waitFor();
        await page.getByRole('button', {name:'刷新模型列表', exact:true}).click();
        await page.getByText('已登录 Codex。以下是当前账号可选的模型。', {exact:true}).waitFor();
        await page.getByText('account-1@example.test', {exact:true}).waitFor();
        await page.getByText(/5 小时额度剩余 80%.*重置/).waitFor();
        await page.getByText('周额度剩余 62.5%', {exact:true}).waitFor();
        const model = page.getByLabel('Codex 模型', {exact:true});
        const effort = page.getByLabel('推理强度', {exact:true});
        const speed = page.getByLabel('响应速度', {exact:true});
        const imageWorkers = page.getByLabel('Codex 图片识别并发');
        assert.equal(await imageWorkers.inputValue(), '4');
        assert.deepEqual(await imageWorkers.locator('option').evaluateAll(nodes => nodes.map(option => option.value)), ['1','2','3','4']);
        await model.selectOption('example-strong');
        assert.deepEqual(await effort.locator('option').evaluateAll(nodes => nodes.map(option => option.value)), ['', 'medium', 'high']);
        assert.deepEqual(await effort.locator('option').allTextContents(), ['跟随模型默认值','中（medium）','高（high）']);
        assert.equal(await speed.isDisabled(), true);
        await effort.selectOption('high');
        const save = page.getByRole('button', {name:'保存设置', exact:true});
        const saved = response => response.request().method() === 'POST'
            && new URL(response.url()).pathname === '/api/desktop/models' && response.ok();
        await Promise.all([page.waitForResponse(saved), save.click()]);
        await page.getByText('已保存，对下次启动的任务生效。', {exact:true}).waitFor();
        await model.selectOption('');
        await effort.selectOption('medium');
        await speed.selectOption('fast');
        await imageWorkers.selectOption('3');
        await Promise.all([page.waitForResponse(saved), save.click()]);
        await page.getByText('已保存，对下次启动的任务生效。', {exact:true}).waitFor();
        await page.getByRole('button', {name:'重新登录或切换账号', exact:true}).click();
        await page.getByRole('button', {name:'刷新模型列表', exact:true}).click();
        await page.getByText('account-2@example.test', {exact:true}).waitFor();
        await page.getByText('只读取到部分 Codex 模型，请刷新列表。', {exact:true}).waitFor();
        await page.getByRole('link', {name:'返回研究台'}).click();
        await page.getByRole('link', {name:'邮件设置', exact:true}).click();
        await page.getByLabel('邮箱地址').fill('owner@example.invalid');
        await page.getByLabel('SMTP 服务器').fill('smtp.example.invalid');
        const code = page.getByLabel('SMTP 授权码');
        await code.fill('mail-ui-fixture-code');
        await page.getByRole('button', {name:'保存设置', exact:true}).click();
        await page.getByText('已保存。请发送一封测试邮件验证设置。', {exact:true}).waitFor();
        assert.equal(await code.inputValue(), '');
        await page.route('**/api/desktop/mail/test', route => route.fulfill({json:{sent:true}}), {times:1});
        await page.getByRole('button', {name:'发送测试邮件', exact:true}).click();
        await page.getByText(/测试邮件已发送到已保存的邮箱/).waitFor();
        await page.reload();
        await page.getByText('已保存邮件设置。', {exact:true}).waitFor();
        assert.equal(await page.getByLabel('邮箱地址').inputValue(), 'owner@example.invalid');
        assert.equal(await code.inputValue(), '');
        assert.deepEqual(pageErrors, []);
    } catch (error) {
        await failureScreenshot(page, 'desktop-portal');
        throw error;
    } finally {
        await browser.close();
    }
}

run().catch(error => {
    console.error(error);
    process.exitCode = 1;
});
