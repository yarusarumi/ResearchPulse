"""Synthetic identities and credentials shared by Feishu API and browser tests."""
import pytest
from cryptography.fernet import Fernet

from neuroei import accounts

SCOPE = 'offline_access drive:drive:readonly docx:document:readonly'
PASSWORD = 'review-password-1'


@pytest.fixture
def oauth_env(monkeypatch):
    monkeypatch.delenv('NEUROEI_DESKTOP', raising=False)
    monkeypatch.setenv('FEISHU_APP_ID', 'offline-app-id')
    monkeypatch.setenv('FEISHU_APP_SECRET', 'offline-app-secret')
    monkeypatch.setenv('NEUROEI_PUBLIC_ORIGIN', 'https://research.example.test')
    monkeypatch.setenv('NEUROEI_FEISHU_TOKEN_KEY', Fernet.generate_key().decode())


def tokens(prefix='user', *, expires=7200):
    return {'access_token': prefix+'-access-secret', 'refresh_token': prefix+'-refresh-secret',
            'expires_in': expires, 'refresh_token_expires_in': 604800, 'scope': SCOPE}


def identity(login='alice'):
    return {'open_id': 'open-'+login, 'name': login.title()}


def member(store, login='alice'):
    return accounts.create(store, login, login.title(), PASSWORD, 'member')
