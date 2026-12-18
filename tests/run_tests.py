"""Use separate processes so CPU import tests run before any compiler loads."""
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
env['PYTHONPATH'] = str(root / 'src') + os.pathsep + env.get('PYTHONPATH', '')
suites = sorted((root / 'tests').rglob('test_*.py'))
if not suites:
    raise SystemExit('No tests found.')
for test in suites:
    print('Suite', test.name, flush=True)
    cmd = [sys.executable, '-m', 'pytest', '-q', '-p', 'no:cacheprovider', '-rs', str(test)]
    subprocess.run(cmd, env=env, cwd=root, check=True)
print('PASS:', len(suites), 'suites')
