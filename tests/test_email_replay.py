"""Replay SMTP acknowledgements and one-time links without a network connection."""
import re
import smtplib
import threading
from types import SimpleNamespace

import httpx
import pytest

from neuroei import account_email as mail
from neuroei.portal import make_server
from neuroei.store import Store

ADDRESS = "reader@example.invalid"


@pytest.fixture
def outbox(monkeypatch):
    box = SimpleNamespace(messages=[], replies=[], waits=[], quit_error=None, sent=threading.Event())
    env = {"NEUROEI_SMTP_HOST": "smtp.example.invalid", "NEUROEI_MAIL_FROM": "lab@example.invalid",
           "NEUROEI_PUBLIC_ORIGIN": "https://lab.example.invalid/"}
    monkeypatch.setattr(mail, 'os', SimpleNamespace(environ=env))
    monkeypatch.setattr(mail, 'sleep', box.waits.append)
    monkeypatch.setattr(mail, 'ssl', SimpleNamespace(create_default_context=object))

    class Transport:
        def __init__(self, host, port, timeout):
            assert (host, port) == ('smtp.example.invalid', 587)
            self.encrypted = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            if box.quit_error:
                raise box.quit_error

        def starttls(self, context):
            self.encrypted = True

        def send_message(self, message):
            assert self.encrypted
            box.messages.append(message)
            box.sent.set()
            if box.replies:
                raise box.replies.pop(0)

    monkeypatch.setattr(mail.smtplib, 'SMTP', Transport)
    box.mailer = mail.SMTPMailer.configured()
    return box


def test_web_registration_and_email_change_follow_rendered_links(tmp_path, outbox):
    server = make_server(Store(tmp_path), 0, legacy_execution_enabled=False)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'
    try:
        with httpx.Client(base_url=base, trust_env=False) as client:
            login = client.get('/login')
            client.headers.update({'Origin': base, 'X-Review-Token': re.search(r"const token='([^']+)'", login.text)[1]})

            def follow_link(action, form, completion):
                outbox.sent.clear()
                path = f'/api/account/{action}'
                assert client.post(path+'/email', json=form).status_code == 202
                assert outbox.sent.wait(3)
                message = outbox.messages[-1]
                assert message['To'] == form['email']
                link = re.search(r'https://lab.example.invalid(\S+)', message.get_content())[1]
                page, token = link.split('#')
                assert page == f'/account/{action}' and client.get(page).status_code == 200
                assert client.post(path+'/complete', json={'token': token, **completion}).json() == {'done': True}

            credentials = {'username': 'reader', 'password': 'fixture-pass'}
            follow_link('register', {'email': ADDRESS}, {**credentials, 'display_name': '读者'})
            assert client.post('/api/login', json=credentials).status_code == 200
            assert 'href="/account/bind"' in client.get('/').text
            follow_link('bind', {'email': 'new@example.invalid', 'password': credentials['password']}, {})
            change = {'current_password': credentials['password'], 'new_password': 'new-fixture-pass'}
            assert client.post('/api/password', json=change).json()['relogin']
            assert client.get('/').headers['location'] == '/login'
            credentials['password'] = change['new_password']
            assert client.post('/api/login', json=credentials).status_code == 200
            assert client.post('/api/logout', json={}).json()['signed_out']
    finally:
        server.shutdown()
        server.server_close()
        thread.join(3)


def test_verification_accepted_before_quit_stays_single_use(tmp_path, outbox):
    store = Store(tmp_path)
    token, name = mail.issue(store, 'register', ADDRESS)
    outbox.quit_error = smtplib.SMTPServerDisconnected()
    mail.deliver(outbox.mailer, ADDRESS, 'register', token, name)
    message, = outbox.messages
    assert message['To'] == ADDRESS and '注册' in message['Subject']
    assert f'https://lab.example.invalid/account/register#{token}' in message.get_content()
    assert not outbox.waits
    mail.complete(store, 'register', token, username='reader', display_name='读者', password='fixture-pass')
    with pytest.raises(ValueError, match=mail.INVALID_LINK):
        mail.complete(store, 'register', token)
    with pytest.raises(mail.TooManyEmails):
        mail.issue(store, 'reset', ADDRESS)


@pytest.mark.parametrize('daily', [True, False])
def test_unknown_delivery_is_not_masked_by_quit_or_retried(outbox, daily):
    outbox.replies.append(TimeoutError())
    outbox.quit_error = smtplib.SMTPResponseException(421, b'closing')
    with pytest.raises(mail.DeliveryUnconfirmed):
        if daily:
            outbox.mailer.send_daily_report(ADDRESS, '日报', '摘要')
        else:
            mail.deliver(outbox.mailer, ADDRESS, 'reset', 't' * 43, 'reader')
    assert len(outbox.messages) == 1 and not outbox.waits


def test_explicit_temporary_rejection_retries_same_link_until_permanent_refusal(outbox):
    outbox.replies = [smtplib.SMTPRecipientsRefused({ADDRESS: (450, b'busy')}),
                      smtplib.SMTPDataError(550, b'refused')]
    outbox.quit_error = smtplib.SMTPResponseException(421, b'closing')
    with pytest.raises(smtplib.SMTPDataError) as exc:
        mail.deliver(outbox.mailer, ADDRESS, 'reset', 't' * 43, 'reader')
    assert exc.value.smtp_code == 550 and outbox.waits == [1]
    first, second = outbox.messages
    assert first.get_content() == second.get_content()
    assert '用户名：reader' in first.get_content()


@pytest.mark.parametrize('first', ['reset', 'bind'])
def test_changed_email_or_password_invalidates_pending_link(tmp_path, first):
    store = Store(tmp_path)
    user = mail.accounts.create(store, 'reader', '读者', 'fixture-pass', email=ADDRESS)
    target = 'new@example.invalid'
    with pytest.raises(mail.WrongCurrentPassword):
        mail.issue(store, 'bind', target, account=user, password='wrong')
    bind, _ = mail.issue(store, 'bind', target, account=user, password='fixture-pass')
    reset, name = mail.issue(store, 'reset', ADDRESS)
    assert name == 'reader'
    links = {'bind': bind, 'reset': reset}
    mail.complete(store, first, links.pop(first), account=user, password='fixture-new-pass')
    remaining, token = links.popitem()
    with pytest.raises(ValueError, match=mail.INVALID_LINK):
        mail.complete(store, remaining, token, account=user, password='fixture-other-pass')
    current = mail.accounts.find(store, user['user_id'])
    assert current['verified_email'] == (target if first == 'bind' else ADDRESS)
    assert (current['password_hash'] != user['password_hash']) == (first == 'reset')


@pytest.mark.parametrize('key,value', [
    ('PUBLIC_ORIGIN', 'https://lab.example.invalid/redirect'),
    ('SMTP_PORT', '65536'),
    ('SMTP_SECURITY', 'plain'),
    ('SMTP_USERNAME', 'unpaired'),
    ('MAIL_FROM', 'not-an-address'),
])
def test_invalid_mail_settings_fail_before_submission(outbox, key, value):
    mail.os.environ['NEUROEI_' + key] = value
    with pytest.raises(ValueError):
        mail.SMTPMailer.configured()
    assert not outbox.messages
