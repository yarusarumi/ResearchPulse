"""Optional, isolated in-process regression run. Default test behavior stays unchanged."""
import smtplib
import socket
import subprocess
from http.server import HTTPServer
from weakref import WeakSet

import pytest


def pytest_addoption(parser):
    parser.addoption('--fast', action='store_true', help='Run offline tests without external processes')


def pytest_configure(config):
    config.addinivalue_line('markers', 'process: requires a real subprocess or browser')


def pytest_collection_modifyitems(config, items):
    if config.getoption('fast'):
        external = [item for item in items if item.get_closest_marker('process')]
        config.hook.pytest_deselected(items=external)
        items[:] = [item for item in items if item not in external]


@pytest.fixture(scope='session', autouse=True)
def fast_offline(request):
    if not request.config.getoption('fast'):
        yield
        return

    from neuroei import accounts
    from neuroei.store import Store

    root = request.getfixturevalue('tmp_path_factory').getbasetemp().resolve()
    open_db = Store.connect

    def open_fixture(store):
        db = open_db(store)
        if not store.read_only and store.path.resolve().is_relative_to(root):
            db.execute('PRAGMA synchronous=OFF')
        return db

    # Only the HTTP servers created by this test process may receive a connection.
    servers = WeakSet()
    bind = HTTPServer.server_bind
    serve = HTTPServer.serve_forever
    resolve = socket.getaddrinfo
    connect = socket.socket.connect

    def bind_fixture(server):
        if server.server_address != ('127.0.0.1', 0):
            pytest.fail('--fast requires a temporary loopback server')
        bind(server)
        servers.add(server)

    def resolve_fixture(host, port, *args, **kwargs):
        if host != '127.0.0.1':
            pytest.fail('--fast blocked an external DNS lookup')
        return resolve(host, port, *args, **kwargs)

    def connect_fixture(sock, address):
        if not any(server.fileno() >= 0 and server.server_address == address for server in servers):
            pytest.fail('--fast blocked an unexpected network connection')
        return connect(sock, address)

    def blocked(*args, **kwargs):
        pytest.fail('--fast requires an offline substitute')

    with pytest.MonkeyPatch.context() as patch:
        # Keep real hashes, SQLite transactions and restarts. Only the full run pays for
        # production password cost, disk flushes and long HTTP server shutdown polling.
        patch.setitem(accounts._SCRYPT, 'n', 64)
        patch.setattr(Store, 'connect', open_fixture)
        patch.setattr(HTTPServer, 'serve_forever', lambda self, poll_interval=0.02: serve(self, poll_interval))
        for key in ('OPENAI_API_KEY', 'DEEPSEEK_API_KEY', 'NEUROEI_DESKTOP_PROFILE', 'NEUROEI_SMTP_HOST'):
            patch.delenv(key, raising=False)
        patch.setenv('NEUROEI_BIND', '127.0.0.1')
        patch.setattr(HTTPServer, 'server_bind', bind_fixture)
        patch.setattr(socket, 'getaddrinfo', resolve_fixture)
        patch.setattr(socket.socket, 'connect', connect_fixture)
        patch.setattr(socket.socket, 'connect_ex', blocked)
        patch.setattr(smtplib.SMTP, 'connect', blocked)
        patch.setattr(subprocess.Popen, '__init__', blocked)
        yield
