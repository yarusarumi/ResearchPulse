from contextlib import closing

import httpx
import pytest

from neuroei import accounts, literature_preferences as preferences
from neuroei.contracts import DiscoveryResult as EventDiscoveryResult, RecommendationRequest
from neuroei.discovery import discover, select_recommendations
from neuroei.discovery_sources import DiscoverySources
from neuroei.literature_source_verification import verify_source
from neuroei.recommendation_jobs import enqueue, process_one
from neuroei.recommendation_pipeline import direction_request
from neuroei.recommendation_worker import execution
from neuroei.research_workspace import create_project
from neuroei.store import Store
from neuroei.wechat_discovery import discover_wechat_accounts
from test_recommendation_events import empty, request


@pytest.mark.parametrize('invalid', [0, 21, True, '7'])
def test_invalid_recommendation_limit(tmp_path, invalid):
    with closing(Store(tmp_path)) as store:
        with pytest.raises(ValueError, match='1–20'):
            preferences.update(store, 'owner', {'max_recommendations': invalid})


def test_scoped_sources_apply_only_to_their_own_frozen_jobs(tmp_path, monkeypatch):
    from functools import partial

    from neuroei.directions import save_direction
    from neuroei.discovery_journals import plan_journal_sources
    from neuroei.discovery_official_plan import plan_official_sources

    with closing(Store(tmp_path)) as store:
        owner = accounts.create(store, 'owner', 'Owner', 'testing-fixture-password')
        stranger = accounts.create(store, 'stranger', 'Stranger', 'testing-fixture-password')
        user = owner['user_id']
        pid = create_project(store, owner, {'title': 'Project', 'background': 'robotics'})['project_id']
        other = create_project(store, owner, {'title': 'Other project'})['project_id']
        did = save_direction(store, {'user_id': 'Owner', 'title': 'Direction', 'project_id': pid,
                                     'questions': ['How to test robot control?'],
                                     'public_queries': ['robot control']}, allow_research_project=True)['direction_id']
        project = preferences.authorize_scope(store, owner, 'project', pid)
        direction = preferences.authorize_scope(store, owner, 'direction', did)
        with pytest.raises((ValueError, PermissionError)):
            preferences.authorize_scope(store, stranger, 'project', pid)
        with pytest.raises((ValueError, PermissionError)):
            preferences.authorize_scope(store, stranger, 'direction', did)

        global_rows = preferences.update(store, user, {'kind': 'journal', 'name': 'Global Journal'})['sources']
        global_id = global_rows[0]['id']
        for source_id in ('arxiv', 'crossref', 'official-rss', 'journal:Cell', 'pubmed', 'web-fallback', global_id):
            preferences.update(store, user, {'source_id': source_id, 'enabled': False}, scope=project)
        added = preferences.update(store, user, {'kind': 'wechat', 'name': 'Robotics Fixture',
                                    'identifier': 'https://mp.weixin.qq.com/s/Fixture012345'}, scope=project,
                                   verify=lambda _: {'title': 'Verified report'})['sources']
        local, = [row for row in added if not row['inherited']]
        assert local['enabled'] and local['verification']['title'] == 'Verified report'
        preferences.update(store, user, {'kind': 'conference', 'name': 'Local Conference'}, scope=direction)
        assert [r['name'] for r in preferences.scoped_preferences(store,user,'project',other)['sources']] == ['Global Journal']
        assert [r['name'] for r in preferences.scoped_preferences(store,user,*direction)['sources']] == [
            'Global Journal', 'Local Conference']

        wire = {**request(), 'user_id': user, 'project_id': pid}
        store.put('recommendation_delivery', wire['request_id'], {'user_id': user, 'project_id': pid,
                  'request_id': wire['request_id'], 'request': wire, 'source_refs': {}, 'trigger_details': {}})
        enqueue(store, owner, {'action': 'progress', 'request_id': wire['request_id']})
        enqueue(store, owner, {'action': 'direction_bootstrap', 'direction_id': did}, as_of='2026-12-06T15:00:00+08:00')
        preferences.update(store, user, {'remove_source_id': local['id']}, scope=project)
        assert preferences.scoped_preferences(store,user,*project)['sources'][0]['enabled'] is False
        assert preferences.load(store, user)['sources'] == global_rows

        observed, accounts_seen = {}, []

        def discover_request(req, sources, *, source_names, wechat_lookup=None, **kwargs):
            observed[req['mode']] = (source_names, tuple(sources.journal_plan['feeds']),
                                     sources.journal_plan['pubmed_exact'], kwargs['web_fallback'])
            if wechat_lookup:
                wechat_lookup(req)
            return empty(req)

        def wechat_lookup(req, provider, *, accounts, **kwargs):
            accounts_seen.extend(row['name'] for row in accounts)
            return [], []

        from types import SimpleNamespace
        provider = SimpleNamespace(close=lambda: None)
        monkeypatch.setattr('neuroei.recommendation_worker.discover_direction', discover_request)
        monkeypatch.setattr('neuroei.recommendation_pipeline.discover_direction', discover_request)
        monkeypatch.setattr('neuroei.recommendation_worker.discover_wechat_accounts', wechat_lookup)
        with closing(DiscoverySources()) as sources:
            execute = execution(store, sources=sources, ranker_factory=lambda *_: None,
                                source_planner=plan_official_sources,
                                journal_planner=partial(plan_journal_sources, pubmed_exact=True),
                                web_factory=lambda *_: provider)
            assert process_one(store, execute=execute)['status'] != 'failed'
            assert process_one(store, execute=execute)['status'] != 'failed'
        lanes, feeds, pubmed, web = observed['progress']
        assert set(lanes).isdisjoint({'arxiv','crossref','journal:Cell',f'custom-journal:{global_id}'})
        assert 'Nature' in feeds and 'Cell' not in feeds and not pubmed and web is None
        assert not any(lane.startswith('official-rss:') for lane in lanes)
        direction_lanes, direction_feeds, direction_pubmed, direction_web = observed['direction_bootstrap']
        assert 'arxiv' in direction_lanes and f'custom-journal:{global_id}' in direction_lanes
        assert any(lane.startswith('custom-conference:') for lane in direction_lanes)
        assert 'Cell' in direction_feeds and direction_pubmed and direction_web is provider
        assert accounts_seen == ['Robotics Fixture']


def test_preferences_are_frozen_per_job_and_apply_to_reviewed_event(tmp_path, monkeypatch):
    with closing(Store(tmp_path)) as store:
        owner = accounts.create(store, 'owner', 'Owner', 'testing-fixture-password')
        user = owner['user_id']
        project = create_project(store, owner, {'title': 'Test project', 'background': 'robot manipulation'})
        wire = {**request(), 'user_id': user, 'project_id': project['project_id']}
        store.put('recommendation_delivery', wire['request_id'], {'user_id': user, 'project_id': project['project_id'],
                  'request_id': wire['request_id'], 'request': wire, 'source_refs': {}, 'trigger_details': {}})
        preferences.update(store, user, {'max_recommendations': 9})
        preferences.update(store, user, {'kind': 'journal', 'name': 'Journal One', 'identifier': '1234-5679'})
        assert preferences.load(store, 'another-user') == {
            'max_recommendations': 5, 'wechat_article_limit': 5, 'sources': []}
        saved = enqueue(store, owner, {'action': 'progress', 'request_id': wire['request_id']})
        preferences.update(store, user, {'max_recommendations': 2})
        observed = []

        def discover(req, source, *, source_names, **kwargs):
            observed.append((req['max_recommendations'], source_names, tuple(source.custom_venues)))
            from neuroei.discovery_contract import DiscoveryResult

            return DiscoveryResult.model_validate(empty(req))

        monkeypatch.setattr('neuroei.recommendation_worker.discover', discover)
        sources = DiscoverySources()
        try:
            done = process_one(store, execute=execution(store, sources=sources, ranker_factory=lambda *_: None))
        finally:
            sources.close()
        assert saved['job_id'] == done['job_id']
        assert store.get('recommendation_event', done['event_id'])['input']['max_recommendations'] == 9
        (limit, used, venues), = observed
        assert limit == 9 and len(venues) == 1 and venues[0] in used

        config = {'direction_id': 'direction', 'user_id': user, 'version': '1', 'updated_at': wire['as_of'],
                  'research_questions': wire['research_questions'], 'queries': wire['queries'], 'constraints': {},
                  'literature_preferences': {'max_recommendations': 8}}
        bootstrap = direction_request(config, as_of=wire['as_of'], bootstrap=True)
        assert RecommendationRequest.model_validate(bootstrap).max_recommendations == 8
        from neuroei.discovery_contract import RecommendationRequest as DiscoveryRequest

        rows = [{'paper_id': str(i), 'question_ids': [wire['research_questions'][0]['id']]} for i in range(9)]
        assert len(select_recommendations(DiscoveryRequest.model_validate(bootstrap), rows)) == 8


def test_custom_crossref_sources_verify_registered_metadata(tmp_path):
    with closing(Store(tmp_path)) as store:
        preferences.update(store, 'owner', {'kind': 'journal', 'name': 'Exact Journal', 'identifier': '1234-5679'})
        rows = preferences.update(store, 'owner', {'kind': 'conference', 'name': 'Robot Science Conference',
                                                  'identifier': 'RSC'})['sources']

    def reply(req):
        journal = 'type:journal-article' in req.url.params['filter']
        kind = 'journal-article' if journal else 'proceedings-article'
        if journal:
            assert 'issn:1234-5679' in req.url.params['filter']
        else:
            assert req.url.params['query.container-title'] == 'Robot Science Conference'
            assert req.url.params['query.bibliographic'] == 'robot control'
        base = {'DOI': '10.1234/relevant', 'title': ['Robot control'], 'type': kind,
                'published': {'date-parts': [[2026, 11, 15]]}}
        matched = {'ISSN': ['1234-5679']} if journal else {'event': {'name': '2026 Robot Science Conference'}}
        return httpx.Response(200, json={'message': {'total-results': 2,
            'items': [{**base, **matched}, {**base, 'DOI': '10.1234/wrong', 'container-title': ['Other venue']}]}})

    sources = DiscoverySources(transport=httpx.MockTransport(reply))
    try:
        sources.configure_custom_venues(rows)
        for lane in sources.custom_venues:
            result = sources.collect(lane, 'robot control', '2026-11-01', '2026-12-01')
            assert result.status == 'ok'
            paper, = result.papers
            assert paper.doi == '10.1234/relevant' and lane in paper.sources
        wire = {**request(), 'queries': ['robot control']}
        wire['constraints'] = {**wire['constraints'], 'query_question_ids': {'robot control': [wire['research_questions'][0]['id']]}}
        result = discover(wire, sources, source_names=tuple(sources.custom_venues))
        validated = EventDiscoveryResult.model_validate(result.model_dump(mode='json'))
        assert [row.source_label for row in validated.source_runs] == ['Exact Journal', 'Robot Science Conference']
    finally:
        sources.close()


def test_custom_wechat_checks_publisher_and_passes_paper_leads(tmp_path):
    article = 'https://mp.weixin.qq.com/s/ExampleShare123'
    with closing(Store(tmp_path)) as store:
        custom = preferences.update(store, 'owner', {'kind': 'wechat', 'name': 'Fixture Lab',
                                                      'identifier': article})['sources']
    wire = {**request(), 'queries': ['robot control']}

    class Web:
        def search(self, query, *, count):
            assert query.startswith('"Fixture Lab" ') and query.endswith('site:mp.weixin.qq.com/s/')
            return {'results': [{'url': article, 'title': 'robot control'}]}

        def fetch_wechat_article(self, url):
            assert url == article
            return {'title': 'robot control',
                    'content': '作者: Fixture Lab\n# robot control\nhttps://arxiv.org/abs/2410.01234'}

    runs, articles = discover_wechat_accounts(wire, Web(), accounts=custom)
    assert runs[0]['source'] == 'wechat:Fixture Lab' and articles[0]['identifiers']


def test_wechat_uses_declared_public_link_and_stops_fetching_via_timed_out_provider():
    import httpx

    known = 'https://mp.weixin.qq.com/s/Fixture012345'
    account = {'name': 'Fixture Lab', 'identifier': known}
    attempted = []

    class Web:
        def search(self, query, count):
            return {'results': [{'title': 'robot control', 'url': f'https://mp.weixin.qq.com/s/Fixture{i:06d}'}
                                for i in range(3)]}

        def fetch_wechat_article(self, url):
            attempted.append(url)
            raise httpx.ReadTimeout('provider timed out')

    def public_page(url):
        if url == known:
            return {'title': 'robot control', 'content': '作者：Fixture Lab\n# robot control\ntext'}

    wire = {**request(), 'queries': ['robot control']}
    runs, articles = discover_wechat_accounts(wire, Web(), accounts=[account], direct_fetch=public_page)
    assert articles[0]['url'] == known
    assert len(attempted) == 1 and attempted[0] != known
    assert runs[0]['error'] == 'ReadTimeout'


def test_add_requires_a_live_sample_and_existing_sources_can_be_rechecked(tmp_path, monkeypatch):
    public = {'DOI': '10.1234/example', 'title': ['Verified source sample'], 'type': 'journal-article',
              'container-title': ['Verified Journal'], 'ISSN': ['1234-5679'], 'author': [{'family': 'Example'}]}
    matches = False

    def crossref(req):
        assert req.url.host == 'api.crossref.org' and 'query.bibliographic' not in req.url.params
        items = [public] if matches else [{**public, 'ISSN': ['1111-1111']}]
        return httpx.Response(200, json={'message': {'items': items, 'total-results': len(items)}})

    monkeypatch.setattr('neuroei.literature_source_verification.DiscoverySources',
                        lambda **options: DiscoverySources(transport=httpx.MockTransport(crossref), **options))
    payload = {'kind': 'journal', 'name': 'Verified Journal', 'identifier': '1234-5679'}
    with closing(Store(tmp_path)) as store:
        with pytest.raises(ValueError, match='没有返回匹配论文'):
            preferences.update(store, 'owner', payload, verify=verify_source)
        assert preferences.load(store, 'owner')['sources'] == []
        matches = True
        source, = preferences.update(store, 'owner', payload)['sources']
        assert 'verification' not in source
        checked, = preferences.update(store, 'owner', {'verify_source_id': source['id']}, verify=verify_source)['sources']
        assert checked['verification']['url'] == 'https://doi.org/10.1234/example'
        preferences.update(store, 'owner', {'remove_source_id': source['id']})
        saved, = preferences.update(store, 'owner', payload, verify=verify_source)['sources']
        assert saved['verification']['title'] == 'Verified source sample'
def test_wechat_article_limit_keeps_its_own_setting_and_feeds_are_opt_in(tmp_path):
    from contextlib import closing
    from neuroei.literature_preferences import load, scoped_preferences, update
    from neuroei.store import Store

    with closing(Store(tmp_path)) as store:
        store.put('literature_preferences', 'reader', {'max_recommendations': 4, 'sources': []})
        assert load(store, 'reader')['wechat_article_limit'] == 5
        saved = update(store, 'reader', {'wechat_article_limit': 12})
        assert (saved['max_recommendations'], saved['wechat_article_limit']) == (4, 12)
        prefs = scoped_preferences(store, 'reader', 'direction', 'existing', default_wechat=True)
        feeds = {row['name']: row['enabled'] for row in prefs['builtins'] if row.get('fulltext_feed')}
        assert feeds == {'机器之心': False, 'PaperWeekly': False}
        assert prefs['wechat_article_limit'] == 12
