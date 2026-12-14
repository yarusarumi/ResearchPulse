"""Pack the portable app code with the existing Windows runtime update launcher."""
import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
DESKTOP = ROOT / 'deployment/desktop'


def build(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, 'x', compression=ZIP_DEFLATED) as archive:
        script = (DESKTOP / 'apply_update.ps1').read_text(encoding='utf-8-sig')
        archive.writestr('apply_update.ps1', script.encode('utf-8-sig'))
        archive.write(DESKTOP / 'apply_update.py', 'apply_update.py')
        archive.write(DESKTOP / 'start_desktop.pyw', 'payload/tools/start_desktop.pyw')
        schedule = (DESKTOP / 'schedule.ps1').read_text(encoding='utf-8-sig')
        archive.writestr('payload/tools/schedule.ps1', schedule.encode('utf-8-sig'))
        archive.writestr('应用更新.cmd', '@echo off\r\n'
                         'chcp 65001 >nul\r\n'
                         'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0apply_update.ps1"\r\n'
                         'pause\r\n')
        source = ROOT / 'src/neuroei'
        for file in sorted(source.rglob('*')):
            relative = file.relative_to(source)
            if file.is_file() and '__pycache__' not in relative.parts and file.suffix in {'.py', '.html', '.md', '.json', '.j2'}:
                archive.write(file, 'payload/app/neuroei/' + relative.as_posix())
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    print(build(parser.parse_args().output.resolve()))
