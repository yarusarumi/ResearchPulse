"""Account-scoped recommendation limits and public discovery sources."""
import json
import re
from hashlib import blake2s
from unicodedata import normalize

DEFAULT_LIMIT = 5
MAX_LIMIT = 20
MAX_VENUES = 12
MAX_WECHAT = 5


def source_label(value):
    return ' '.join(normalize('NFKC', value).split()).casefold()


def load(store, user_id, *, default_limit=DEFAULT_LIMIT):
    try:
        return store.get('literature_preferences', user_id)
    except ValueError:
        return {'max_recommendations': default_limit, 'sources': []}


def update(store, user_id, payload, *, verify=None):
    keys = set(payload)
    addition = keys in ({'kind', 'name'}, {'kind', 'name', 'identifier'})
    recheck = keys == {'verify_source_id'}
    if addition:
        from .wechat_discovery import canonical_wechat_article

        kind, name, identifier = payload['kind'], payload['name'], payload.get('identifier', '')
        if (kind not in ('journal', 'conference', 'wechat') or not isinstance(name, str)
                or not isinstance(identifier, str) or not 1 <= len(name.strip()) <= 180
                or any(ord(char) < 32 for char in name) or len(identifier) > 600
                or (kind == 'wechat' and '"' in name)):
            raise ValueError('请填写有效的来源名称。')
        name, identifier = name.strip(), identifier.strip()
        if kind == 'journal' and identifier:
            compact = identifier.replace('-', '').upper()
            if not re.fullmatch(r'[0-9]{7}[0-9X]', compact):
                raise ValueError('请填写 8 位 ISSN，例如 1234-5679。')
            identifier = compact[:4] + '-' + compact[4:]
        if kind == 'conference' and identifier and not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9 .&+/-]{0,29}', identifier):
            raise ValueError('请填写会议简称，例如 ICRA。')
        if kind == 'wechat' and identifier:
            identifier = canonical_wechat_article(identifier)
            if not identifier:
                raise ValueError('请提供 mp.weixin.qq.com 的公开文章链接。')
        key = blake2s(f'{kind}:{source_label(name)}'.encode(), digest_size=8).hexdigest()
        source = {'id': key, 'kind': kind, 'name': name, 'identifier': identifier}
        if any(row['id'] == key for row in load(store, user_id)['sources']):
            raise ValueError('该来源已添加。')
    elif recheck:
        source = next((row for row in load(store, user_id)['sources'] if row['id'] == payload['verify_source_id']), None)
        if source is None or verify is None:
            raise ValueError('请选择要验证的来源。')
    elif keys == {'max_recommendations'}:
        limit = payload['max_recommendations']
        if type(limit) is not int or not 1 <= limit <= MAX_LIMIT:
            raise ValueError(f'推荐上限请选择 1–{MAX_LIMIT} 篇。')
    elif keys != {'remove_source_id'} or not isinstance(payload['remove_source_id'], str):
        raise ValueError('请选择要保存的文献设置。')

    if verify and (addition or recheck):
        source = {**source, 'verification': verify(source)}

    with store.transaction() as db:
        db.execute('BEGIN IMMEDIATE')
        preferences = load(store, user_id)
        rows = preferences['sources']
        if addition:
            if any(row['id'] == key for row in rows):
                raise ValueError('该来源已添加。')
            size = sum((row['kind'] == 'wechat') == (kind == 'wechat') for row in rows)
            if size >= (MAX_WECHAT if kind == 'wechat' else MAX_VENUES):
                raise ValueError(f'最多添加 {MAX_VENUES} 个期刊或会议和 {MAX_WECHAT} 个公众号。')
            rows.append(source)
        elif recheck:
            if not any(row['id'] == source['id'] for row in rows):
                raise ValueError('该来源已移除。')
            preferences['sources'] = [source if row['id'] == source['id'] else row for row in rows]
        elif keys == {'max_recommendations'}:
            preferences['max_recommendations'] = limit
        else:
            preferences['sources'] = [row for row in rows if row['id'] != payload['remove_source_id']]
        db.execute('INSERT OR REPLACE INTO objects VALUES (?,?,?)',
                   ('literature_preferences', user_id, json.dumps(preferences, ensure_ascii=False)))
    return preferences
