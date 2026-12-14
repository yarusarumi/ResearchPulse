"""Exercise the portable updater against a tiny isolated installation."""
import os
from zipfile import ZipFile

import pytest

from deployment.desktop import apply_update as updater
from scripts import build_update_patch


def test_patch_includes_all_desktop_and_report_templates(tmp_path):
    templates = build_update_patch.ROOT / 'src/neuroei/templates'
    with ZipFile(build_update_patch.build(tmp_path / 'patch.zip')) as patch:
        for path in templates.iterdir():
            if path.is_file():
                assert patch.read(f'payload/app/neuroei/templates/{path.name}') == path.read_bytes()


@pytest.mark.parametrize('fault', ['none', 'invalid_source', 'replace_failed'])
def test_update_preserves_profile_and_recovers_previous_files(tmp_path, monkeypatch, fault):
    install, payload = tmp_path / '中文 研究台', tmp_path / 'patch'
    app = install / 'app/neuroei'
    new = payload / 'app/neuroei'
    for directory in (app, new, install / 'runtime', install / 'data'):
        directory.mkdir(parents=True)
    (install / 'runtime/pythonw.exe').touch()
    profile = install / 'data/workspace'
    profile.write_bytes(b'private workspace')
    (app / 'config.py').write_bytes(b'original = True')
    (new / 'config.py').write_bytes(b'original = False')
    (app / 'desktop.py').write_bytes(b'version = 1')
    (new / 'desktop.py').write_bytes(b'version = 2')
    (new / 'added.py').write_bytes(b'invalid =' if fault == 'invalid_source' else b'enabled = True')
    stops = []
    monkeypatch.setattr(updater, 'stop_idle_instance', stops.append)
    if fault == 'none':
        backup = updater.apply_update(install, payload)
        assert (backup / 'previous/app/neuroei/desktop.py').read_bytes() == b'version = 1'
        assert (app / 'desktop.py').read_bytes() == b'version = 2' and (app / 'added.py').exists()
    else:
        original = os.replace

        def replace(source, target):
            if target == app / 'desktop.py':
                raise PermissionError('file busy')
            original(source, target)

        if fault == 'replace_failed':
            monkeypatch.setattr(updater.os, 'replace', replace)
        with pytest.raises(SyntaxError if fault == 'invalid_source' else PermissionError):
            updater.apply_update(install, payload)
        assert (app / 'desktop.py').read_bytes() == b'version = 1' and not (app / 'added.py').exists()
    assert (app / 'config.py').read_bytes() == (b'original = False' if fault == 'none' else b'original = True')
    assert stops == ([] if fault == 'invalid_source' else [install])
    assert profile.read_bytes() == b'private workspace'
