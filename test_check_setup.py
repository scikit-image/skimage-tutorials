import os
from pathlib import Path
import shutil
import subprocess
import sys


def test_check_setup_ascii(tmp_path):
    script = shutil.copy(Path(__file__).with_name('check_setup.py'), tmp_path)
    (tmp_path / 'requirements.txt').write_text(
        'packaging >= 1.0\npackaging >= 999\npackaging\n'
    )
    output = subprocess.check_output(
        [sys.executable, str(script)],
        env=dict(os.environ, PYTHONIOENCODING='ascii'),
    ).decode('ascii')
    assert [line.split()[0] for line in output.splitlines()] == [
        '[OK]', '[X]', '[OK]'
    ]
