"""Account defaults and per-project or per-direction discovery sources."""
import json
import re
from hashlib import blake2s
from pathlib import Path
from unicodedata import normalize

DEFAULT_LIMIT = 5
MAX_LIMIT = 20
DEFAULT_WECHAT_ARTICLE_LIMIT = 5
MAX_WECHAT_ARTICLE_LIMIT = 20
MAX_VENUES = 12
MAX_WECHAT = 5
BUILTINS = {
    'arxiv': 'arXiv', 'crossref': 'Crossref / OpenAlex',
    'official-rss': 'RSS 机器人会议', 'pmlr': 'PMLR／ICML', 'neurips': 'NeurIPS',
    'journal:Nature': 'Nature', 'journal:Science Robotics': 'Science Robotics', 'journal:Cell': 'Cell',
    'pubmed': 'PubMed 期刊摘要补查', 'web-fallback': 'AI 联网补查',
}


def builtin_sources():
    from .wechat_accounts import WECHAT_ACCOUNTS, WECHAT_FEEDS

    names = [*(row['name'] for row in WECHAT_ACCOUNTS), *WECHAT_FEEDS]
    return {**BUILTINS, **{'wechat:'+name: name for name in names}}


def builtin_kind(source_id):
    if source_id in ('official-rss', 'pmlr', 'neurips'):
        return 'conference'
    if source_id == 'pubmed' or source_id.startswith('journal:'):
        return 'journal'
    return 'wechat' if source_id.startswith('wechat:') else 'builtin'


def authorize_scope(store, account, scope_type, scope_id):
    if scope_type not in ('project', 'direction') or not isinstance(scope_id, str) or not scope_id:
        raise ValueError('请选择项目或关注方向。')
    if scope_type == 'project':
        from .research_workspace import project_for

        if project_for(store, account, scope_id)['owner_id'] != account['user_id']:
            raise PermissionError('只有项目所有者可以设置来源。')
    else:
        from .directions import load_direction

        scope_id = load_direction(store, account['display_name'], scope_id)['direction_id']
    return scope_type, scope_id


def scoped_preferences(store, user_id, scope_type, scope_id, *, default_limit=DEFAULT_LIMIT, default_wechat=False):
    from .wechat_accounts import WECHAT_FEEDS

    global_preferences = load(store, user_id, default_limit=default_limit)
    key = f'{user_id}:{scope_type}:{scope_id}'
    policy = local_preferences(store, key)
    overrides = policy['overrides']
    inherited = {row['id']: row for row in global_preferences['sources']}
    own = {row['id']: row for row in policy['sources']}
    rows = [{**row, 'enabled': overrides.get(sid, True), 'inherited': sid not in own}
            for sid, row in {**inherited, **own}.items()]
    return {'max_recommendations': global_preferences['max_recommendations'],
            'wechat_article_limit': global_preferences['wechat_article_limit'], 'sources': rows,
            'builtins': [{'id': sid, 'name': name,
                          'kind': builtin_kind(sid),
                          **({'fulltext_feed': True} if name in WECHAT_FEEDS else {}),
                          'enabled': overrides.get(sid, not sid.startswith('wechat:') or
                                                   (scope_type == 'direction' and default_wechat and name not in WECHAT_FEEDS))}
                         for sid, name in builtin_sources().items()],
            'overrides': overrides}


def local_preferences(store, key):
    try:
        return store.get('literature_scope_preferences', key)
    except ValueError:
        return {'sources': [], 'overrides': {}}


def source_label(value):
    return ' '.join(normalize('NFKC', value).split()).casefold()


JMLR = 'Journal of Machine Learning Research'
JOURNALS = json.loads(Path(__file__).with_name('journal_catalog.json').read_text(encoding='utf-8'))
JOURNAL_NAMES = {source_label(title): title for title in JOURNALS}
JOURNAL_NAMES.update({name[4:]: title for name, title in JOURNAL_NAMES.items() if name.startswith('the ')})
JOURNAL_NAMES.update({'jmlr': JMLR, 'pnas': 'Proceedings of the National Academy of Sciences',
                      'ieee t-ro': 'IEEE Transactions on Robotics',
                      'ieee ra-l': 'IEEE Robotics and Automation Letters',
                      'ieee tpami': 'IEEE Transactions on Pattern Analysis and Machine Intelligence',
                      'ijrr': 'The International Journal of Robotics Research'})
PREPRINTS = {'biorxiv': 'bioRxiv', 'medrxiv': 'medRxiv'}


def expected_journal(venue):
    return (JOURNAL_NAMES.get(source_label(venue['name'])) or venue.get('registered_title')
            or venue.get('verification', {}).get('venue'))


def load(store, user_id, *, default_limit=DEFAULT_LIMIT):
    try:
        return {'wechat_article_limit': DEFAULT_WECHAT_ARTICLE_LIMIT, **store.get('literature_preferences', user_id)}
    except ValueError:
        return {'max_recommendations': default_limit, 'wechat_article_limit': DEFAULT_WECHAT_ARTICLE_LIMIT, 'sources': []}


def update(store, user_id, payload, *, verify=None, scope=None, default_wechat=False):
    keys = set(payload)
    storage = 'literature_scope_preferences' if scope else 'literature_preferences'
    key_id = f'{user_id}:{scope[0]}:{scope[1]}' if scope else user_id
    read = (lambda: local_preferences(store, key_id)) if scope else (lambda: load(store, user_id))
    addition = keys in ({'kind', 'name'}, {'kind', 'name', 'identifier'})
    recheck = keys == {'verify_source_id'}
    toggle = keys == {'source_id', 'enabled'} and scope is not None
    if addition:
        from .wechat_discovery import canonical_wechat_article

        kind, name, identifier = payload['kind'], payload['name'], payload.get('identifier', '')
        if (kind not in ('journal', 'preprint', 'conference', 'wechat') or not isinstance(name, str)
                or not isinstance(identifier, str) or not 1 <= len(name.strip()) <= 180
                or any(ord(char) < 32 for char in name) or len(identifier) > 600
                or (kind == 'wechat' and '"' in name)):
            raise ValueError('请填写有效的来源名称。')
        name, identifier = name.strip(), identifier.strip()
        label = source_label(name)
        if kind == 'preprint' or (kind == 'journal' and label in PREPRINTS):
            if label not in PREPRINTS or identifier:
                raise ValueError('预印本支持 bioRxiv 或 medRxiv，无需填写 ISSN。')
            kind, name = 'preprint', PREPRINTS[label]
        if kind == 'journal' and identifier:
            compact = identifier.replace('-', '').upper()
            if not re.fullmatch(r'[0-9]{7}[0-9X]', compact):
                raise ValueError('请填写 8 位 ISSN，例如 1234-5679。')
            identifier = compact[:4] + '-' + compact[4:]
        if kind == 'journal' and label in JOURNAL_NAMES:
            name = JOURNAL_NAMES[label]
            issns = JOURNALS[name]
            if identifier and identifier not in issns:
                raise ValueError(f'{name} 与所填 ISSN 不符，请核对或留空。')
            identifier = identifier or issns[0]
        if kind == 'conference' and identifier and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9 .&+/-]{0,29}', identifier):
            raise ValueError('请填写会议简称，例如 ICRA。')
        if kind == 'wechat' and identifier:
            identifier = canonical_wechat_article(identifier)
            if not identifier:
                raise ValueError('请提供 mp.weixin.qq.com 的公开文章链接。')
        key = blake2s(f'{kind}:{source_label(name)}'.encode(), digest_size=8).hexdigest()
        source = {'id': key, 'kind': kind, 'name': name, 'identifier': identifier}
        if any(row['id'] == key for row in read()['sources']):
            raise ValueError('该来源已添加。')
    elif recheck:
        source = next((row for row in read()['sources'] if row['id'] == payload['verify_source_id']), None)
        if source is None or verify is None:
            raise ValueError('请选择要验证的来源。')
    elif toggle:
        if not isinstance(payload['source_id'], str) or type(payload['enabled']) is not bool:
            raise ValueError('请选择要启用或停用的来源。')
    elif not scope and keys == {'max_recommendations'}:
        limit = payload['max_recommendations']
        if type(limit) is not int or not 1 <= limit <= MAX_LIMIT:
            raise ValueError(f'推荐上限请选择 1–{MAX_LIMIT} 篇。')
    elif not scope and keys == {'wechat_article_limit'}:
        limit = payload['wechat_article_limit']
        if type(limit) is not int or not 1 <= limit <= MAX_WECHAT_ARTICLE_LIMIT:
            raise ValueError(f'每个公众号的读取上限请选择 1–{MAX_WECHAT_ARTICLE_LIMIT} 篇。')
    elif keys != {'remove_source_id'} or not isinstance(payload['remove_source_id'], str):
        raise ValueError('请选择要保存的文献设置。')

    if verify and (addition or recheck):
        source = {**source, 'verification': verify(source)}
        if source['kind'] == 'journal' and not source['identifier']:
            source['identifier'] = source['verification'].get('issn', '')

    with store.transaction() as db:
        db.execute('BEGIN IMMEDIATE')
        if scope:
            from .scope_deletion import require_active

            require_active(store, db=db, **{scope[0]+'_id': scope[1]})
        preferences = read()
        rows = preferences['sources']
        if addition:
            if any(row['id'] == key or (kind == 'journal' and row['kind'] == kind and source['identifier']
                                       and row['identifier'] == source['identifier']) for row in rows):
                raise ValueError('该来源已添加。')
            size = sum((row['kind'] == 'wechat') == (kind == 'wechat') for row in rows)
            if size >= (MAX_WECHAT if kind == 'wechat' else MAX_VENUES):
                raise ValueError(f'最多添加 {MAX_VENUES} 个学术来源和 {MAX_WECHAT} 个公众号。')
            rows.append(source)
            if scope:
                preferences['overrides'].pop(source['id'], None)
        elif recheck:
            if not any(row['id'] == source['id'] for row in rows):
                raise ValueError('该来源已移除。')
            preferences['sources'] = [source if row['id'] == source['id'] else row
                                      for row in rows]
        elif toggle:
            sid = payload['source_id']
            valid_ids = {row['id'] for row in (*rows, *load(store, user_id)['sources'])}
            if sid not in valid_ids and sid not in builtin_sources():
                raise ValueError('找不到这个来源。')
            preferences['overrides'][sid] = payload['enabled']
        elif keys == {'max_recommendations'}:
            preferences['max_recommendations'] = limit
        elif keys == {'wechat_article_limit'}:
            preferences['wechat_article_limit'] = limit
        else:
            preferences['sources'] = [row for row in rows if row['id'] != payload['remove_source_id']]
            if scope:
                preferences['overrides'].pop(payload['remove_source_id'], None)
        db.execute('INSERT OR REPLACE INTO objects VALUES (?,?,?)',
                   (storage, key_id, json.dumps(preferences, ensure_ascii=False)))
    return scoped_preferences(store, user_id, *scope, default_wechat=default_wechat) if scope else preferences
