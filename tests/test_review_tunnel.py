"""The review-console transport is exercised locally with no SSH server or credentials."""
import threading
from unittest.mock import Mock

import pytest

from neuroei import review_tunnel as tunnel


@pytest.mark.parametrize('value', ['0', '65536', 'local'])
def test_invalid_port_is_rejected_before_transport_setup(value):
    with pytest.raises(SystemExit) as error:
        tunnel.main(['--port', value])
    assert error.value.code == 2


@pytest.mark.parametrize(('fault', 'code', 'message'), [
    ('no_password', 2, 'not set'), ('connect', 1, 'connection failed'),
    ('no_transport', 1, 'connection failed'), ('occupied', 1, 'cannot bind'),
    ('disconnect', 1, 'connection lost'), ('server_error', 1, 'tunnel failed'),
    ('interrupt', 0, 'ready')])
def test_console_startup_never_logs_credentials_or_leaves_a_session_open(monkeypatch, capsys, fault, code, message):
    client, transport, server = Mock(), Mock(), Mock()
    factory = Mock(return_value=client)
    listener = Mock(return_value=server)
    monkeypatch.setattr(tunnel.paramiko, 'SSHClient', factory)
    monkeypatch.setattr(tunnel, '_TunnelServer', listener)
    monkeypatch.setenv('NEUROEI_SSH_PASSWORD', 'secret-fixture')
    client.get_transport.return_value = None if fault == 'no_transport' else transport
    server.disconnected.is_set.return_value = fault == 'disconnect'
    if fault == 'no_password':
        monkeypatch.delenv('NEUROEI_SSH_PASSWORD')
    elif fault == 'connect':
        client.connect.side_effect = OSError('secret-fixture')
    elif fault == 'occupied':
        listener.side_effect = OSError('secret-fixture')
    elif fault == 'server_error':
        server.serve_forever.side_effect = RuntimeError('secret-fixture')
    elif fault == 'interrupt':
        server.serve_forever.side_effect = KeyboardInterrupt
    assert tunnel.main(['--port', '18080']) == code
    captured = capsys.readouterr()
    assert message in (captured.err + captured.out)
    assert 'secret-fixture' not in captured.err + captured.out
    if fault == 'no_password':
        factory.assert_not_called()
        return
    client.close.assert_called_once()
    assert isinstance(client.set_missing_host_key_policy.call_args.args[0], tunnel.paramiko.RejectPolicy)
    if fault in ('connect', 'no_transport'):
        listener.assert_not_called()
        return
    assert listener.call_args.args[0] == ('127.0.0.1', 18080)
    transport.close.assert_called_once()
    if fault != 'occupied':
        server.server_close.assert_called_once()


def test_handler_forwards_binary_fragments_both_ways_without_an_http_parser():
    request, channel, server = Mock(), Mock(), Mock()
    request.getpeername.return_value = ('127.0.0.1', 40401)
    server.transport.open_channel.return_value = channel
    fragments = [b'first\x00', b'\xffsecond']
    delivered = threading.Event()

    def receive(_size):
        if fragments:
            return fragments.pop(0)
        delivered.wait(timeout=2)
        return b''

    request.recv.side_effect = receive
    reply = threading.Event()

    def get_reply(_size):
        if not reply.wait(timeout=2) or delivered.is_set():
            return b''
        return b'\xfeok'

    channel.recv.side_effect = get_reply
    channel.sendall.side_effect = lambda data: reply.set() if data.endswith(b'second') else None
    request.sendall.side_effect = lambda _: delivered.set()
    tunnel._Handler(request, ('127.0.0.1', 40401), server)
    assert [call.args[0] for call in channel.sendall.call_args_list] == [b'first\x00', b'\xffsecond']
    request.sendall.assert_called_once_with(b'\xfeok')
    assert request.close.called and channel.close.called
    server.shutdown.assert_not_called()


@pytest.mark.parametrize('state', ['active', 'inactive', 'broken'])
def test_channel_failure_is_local_unless_the_session_is_lost(state):
    request, server = Mock(), Mock()
    request.getpeername.side_effect = OSError()
    request.shutdown.side_effect = OSError()
    server.transport.open_channel.side_effect = OSError()
    server.transport.is_active.return_value = state == 'active'
    if state == 'broken':
        server.transport.is_active.side_effect = EOFError()
    tunnel._Handler(request, None, server)
    request.close.assert_called_once()
    assert server.disconnected.set.called == server.shutdown.called == (state != 'active')


def test_disconnection_stops_the_monitor_and_the_local_server():
    transport = Mock()
    transport.is_active.side_effect = EOFError()
    with tunnel._TunnelServer(('127.0.0.1', 0), tunnel._Handler, transport) as server:
        worker = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
        worker.start()
        worker.join(timeout=3)
        assert not worker.is_alive() and not server._monitor.is_alive()
        assert server.disconnected.is_set()
