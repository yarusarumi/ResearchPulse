from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock
from typing import ClassVar

import pytest

from neuroei import ai_backend
from neuroei.config import LLMConfig
from neuroei.llm import ModelFailure


def test_sol_uses_server_runner_before_temporary_relay(tmp_path, monkeypatch):
    monkeypatch.setenv('NEUROEI_AI_BACKEND', 'sol-high')
    monkeypatch.delenv('NEUROEI_AI_BACKEND_FILE', raising=False)
    monkeypatch.delenv('NEUROEI_AI_CODEX_RUNNER', raising=False)
    monkeypatch.setattr(ai_backend.Path, 'home', staticmethod(lambda: tmp_path))
    root = tmp_path / '.config' / 'neuroei'
    root.mkdir(parents=True)
    relay = root / 'codex-temporary-relay'
    relay.touch()
    assert ai_backend.runner() == relay
    server = root / 'codex-runner'
    server.touch()
    assert ai_backend.runner() == server
    config = ai_backend.model_config(LLMConfig(), ai_backend.selected())
    assert (config.model, config.reasoning_effort) == ('gpt-6.2-sol', 'high')


def test_sol_fallback_is_only_used_after_quota(monkeypatch):
    from neuroei.llm import ModelFailure

    class Client:
        config = LLMConfig()
        backend = 'sol-high'
        calls = 0
        held = 0
        last_model = 'gpt-6.2-sol'
        last_usage: ClassVar[dict] = {}
        last_finish_reason = None
        should_stop = None

        def complete(self, *args, **kwargs):
            self.calls += 1
            raise ModelFailure('quota', reason='model_balance_insufficient')

        def close(self):
            pass

        def hold(self, count):
            self.held += count

        def release(self, count):
            self.held -= count

        def remaining(self):
            return 2

    class DeepSeek:
        config = LLMConfig()
        calls = 0
        held = 0
        last_model = 'deepseek-flash'
        last_usage: ClassVar[dict] = {}
        last_finish_reason = 'stop'
        should_stop = None

        def complete(self, *args, **kwargs):
            self.calls += 1
            return '{}'

        def close(self):
            pass

        def hold(self, count):
            self.held += count

        def release(self, count):
            self.held -= count

        def remaining(self):
            return 2

    deepseek = DeepSeek()
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'test-key')
    class Store:
        def audit(self, *args):
            pass
    monkeypatch.setattr('neuroei.llm.FlashClient', lambda *args: deepseek)
    reported = []
    monkeypatch.setenv('NEUROEI_AI_BACKEND', 'sol-high')
    monkeypatch.delenv('NEUROEI_AI_BACKEND_FILE', raising=False)
    with ai_backend.task_selection(lambda: reported.append(True)):
        wrapped = ai_backend.SolFallbackClient(Client(), LLMConfig(), Store(), 'fallback-test')
        assert wrapped.backend == 'sol-high' and wrapped.supports_images
        wrapped.hold(1)
        assert wrapped.remaining() == 2
        assert wrapped.complete('prompt', system='role') == '{}'
        assert wrapped.held == deepseek.held == 1
        wrapped.hold(1)
        assert wrapped.held == deepseek.held == 2
        wrapped.release(2)
        assert wrapped.backend == 'deepseek' and not wrapped.supports_images
        assert wrapped.remaining() == 2 and wrapped.held == deepseek.held == 0
        assert wrapped.last_usage == {} and wrapped.last_finish_reason == 'stop'
        wrapped.should_stop = lambda: False
        assert wrapped.should_stop is deepseek.should_stop
        with pytest.raises(ModelFailure, match='image quota'):
            wrapped.structured('caption', None, 'image', images=['image'])
        assert wrapped.calls == 2
        assert wrapped.complete('next', system='role') == '{}'
        next_stage = ai_backend.SolFallbackClient(Client(), LLMConfig(), Store(), 'fallback-later-stage')
        assert next_stage.complete('later stage', system='role') == '{}'
        assert wrapped.primary.calls == 1 and next_stage.primary.calls == 0
        assert wrapped.fallback_used and wrapped.last_model == 'deepseek-flash'
        assert reported == [True]


def test_model_switch_applies_to_next_task_without_changing_active_task(tmp_path, monkeypatch):
    monkeypatch.setenv('NEUROEI_AI_BACKEND', 'sol-high')
    monkeypatch.setenv('NEUROEI_AI_BACKEND_FILE', str(tmp_path / 'model-choice'))
    monkeypatch.setenv('DEEPSEEK_API_KEY', 'test-key')
    with ai_backend.task_selection(lambda: None):
        ai_backend.set_selected('deepseek')
        assert ai_backend.selected() == 'sol-high'
    assert ai_backend.selected() == 'deepseek'
    ai_backend.set_selected('sol-high')


def test_journal_images_use_four_real_codex_slots_and_slow_after_rate_limit(tmp_path, monkeypatch):
    from neuroei import codex_model_client

    config = LLMConfig(max_concurrency=4, request_attempts=1, max_calls_per_run=20)
    monkeypatch.setattr(ai_backend, '_IMAGE_RATE_LIMIT_COOLDOWN', 0)
    monkeypatch.setattr(codex_model_client, 'codex_login_ready', lambda _: True)
    barrier = Barrier(4)
    reduced = Barrier(2)
    limiter_seen = Event()
    lock = Lock()
    active = peak = rejected = 0

    def run(self, prompt, schema, images):
        nonlocal active, peak, rejected
        with lock:
            active += 1
            peak = max(peak, active)
        try:
            if not limiter_seen.is_set():
                barrier.wait(timeout=3)
                if images[0] == b'rate-limit':
                    rejected += 1
                    limiter_seen.set()
                    raise ModelFailure('temporary', reason='model_rate_limited')
            if images[0] in {b'4', b'5', b'6', b'7'}:
                reduced.wait(timeout=3)
            return '{"transcription":"ok"}', {}
        finally:
            with lock:
                active -= 1

    class Audit:
        def audit(self, *args):
            pass

    monkeypatch.setattr(codex_model_client.CodexModelClient, '_run', run)
    primary = codex_model_client.CodexModelClient(config, Audit(), 'vision', runner=tmp_path / 'fake.exe')
    client = ai_backend.JournalImageClient(primary)
    # Use structured image transport with the same real semaphore as the app.
    from neuroei.feishu_image_ocr import ImageTranscript

    def outcome(image):
        return client.structured('image', ImageTranscript, 'role', images=(image,)).transcription

    try:
        with ThreadPoolExecutor(4) as pool:
            assert list(pool.map(outcome, [b'rate-limit', b'1', b'2', b'3'])) == ['ok'] * 4
            assert peak == 4 and rejected == 1 and primary.calls == 5
            peak = 0
            assert list(pool.map(outcome, [b'4', b'5', b'6', b'7'])) == ['ok'] * 4
            assert peak == 2
    finally:
        client.close()


def test_journal_quota_is_latched_for_waiting_images_and_text_fallback(monkeypatch):
    class Primary:
        config = LLMConfig(max_concurrency=1)
        supports_images = True
        calls = 0

        def structured(self, *args, **kwargs):
            self.calls += 1
            raise ModelFailure('fixture quota', reason='model_quota_exhausted')

    monkeypatch.setenv('NEUROEI_AI_BACKEND', 'sol-high')
    monkeypatch.delenv('NEUROEI_DESKTOP_PROFILE', raising=False)
    monkeypatch.delenv('NEUROEI_AI_BACKEND_FILE', raising=False)
    with ai_backend.task_selection(lambda: None):
        client = ai_backend.JournalImageClient(Primary())
        with ThreadPoolExecutor(4) as pool:
            futures = [pool.submit(client.structured, 'test', None, 'role', images=(b'img',)) for _ in range(8)]
            for future in futures:
                with pytest.raises(ModelFailure) as error:
                    future.result()
                assert error.value.reason == 'model_quota_exhausted'
        assert client.primary.calls == 1
        assert ai_backend._task.get()['quota'] == 'model_quota_exhausted'
    assert ai_backend.selected() == 'sol-high'


@pytest.mark.parametrize('problem', ['no_key', 'held', 'image_quota', 'timeout'])
def test_quota_switch_does_not_send_images_or_overspend_reserved_capacity(problem, monkeypatch):
    from unittest.mock import Mock

    def fail(*args, **kwargs):
        if problem == 'image_quota':
            assert kwargs['images'] == ('figure',)
        primary.calls += 1
        raise ModelFailure('failed', reason='model_timeout' if problem == 'timeout' else 'model_quota_exhausted')

    config = LLMConfig(max_calls_per_run=2)
    primary = Mock(config=config, calls=1, held=int(problem == 'held'), structured=fail)
    monkeypatch.delenv('DEEPSEEK_API_KEY', raising=False)
    wrapped = ai_backend.SolFallbackClient(primary, config, None, 'replay')
    with pytest.raises(ModelFailure) as error:
        wrapped.structured('input', None, 'reader', images=('figure',) if problem == 'image_quota' else ())
    assert error.value.reason == {'image_quota': 'model_quota_exhausted', 'timeout': 'model_timeout',
                                  'held': 'model_budget_insufficient', 'no_key': 'model_not_configured'}[problem]
    assert not wrapped.fallback_used


@pytest.mark.parametrize('value', ['relative', 'invalid_model', 'not_ascii'])
def test_invalid_model_selection_is_not_silently_overwritten(tmp_path, monkeypatch, value):
    monkeypatch.delenv('NEUROEI_DESKTOP_PROFILE', raising=False)
    path = tmp_path / 'choice'
    path.write_bytes(b'unknown' if value == 'invalid_model' else b'\xff')
    monkeypatch.setenv('NEUROEI_AI_BACKEND_FILE', 'choice' if value == 'relative' else str(path))
    with pytest.raises(ModelFailure) as error:
        ai_backend.selected()
    assert error.value.reason == 'model_backend_unavailable'
    if value == 'relative':
        with pytest.raises(ModelFailure):
            ai_backend.set_selected('sol-high')


def test_server_runner_requires_absolute_path_and_login(tmp_path, monkeypatch):
    monkeypatch.delenv('NEUROEI_DESKTOP_PROFILE', raising=False)
    monkeypatch.delenv('DEEPSEEK_API_KEY', raising=False)
    monkeypatch.setenv('NEUROEI_AI_CODEX_RUNNER', 'runner')
    assert not ai_backend.runner_ready() and not ai_backend.deepseek_available()
    with pytest.raises(ValueError):
        ai_backend.set_selected('other')
    with pytest.raises(ModelFailure):
        ai_backend.set_selected('deepseek')
    path = tmp_path / 'runner'
    path.touch()
    monkeypatch.setenv('NEUROEI_AI_CODEX_RUNNER', str(path))
    monkeypatch.setattr('neuroei.codex_model_client.codex_login_ready', lambda supplied: supplied == path)
    assert ai_backend.runner_ready()
