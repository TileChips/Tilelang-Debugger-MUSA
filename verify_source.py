"""Check source inventory. Review deliberate changes before refreshing."""
import argparse
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = root / 'SOURCE.sha256'


def inventory():
    paths = [root / 'pyproject.toml', root / 'verify_source.py']
    for folder in ['src/tilelang_debugger', 'tests', 'examples/musa']:
        paths.extend(p for p in (root / folder).rglob('*') if p.is_file()
                     and p.suffix in {'.py', '.html', '.css', '.js', '.json'})
    for path in sorted(paths, key=lambda x: x.relative_to(root).as_posix()):
        data = path.read_bytes().replace(b'\r\n', b'\n')
        yield hashlib.sha256(data).hexdigest() + '  ' + path.relative_to(root).as_posix() + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    actual = ''.join(inventory())
    if args.refresh:
        manifest.write_bytes(actual.encode('utf8'))
    saved = manifest.read_text(encoding='utf8')
    if actual != saved:
        print('\n'.join(sorted(set(actual.splitlines()) ^ set(saved.splitlines()))))
        raise SystemExit('Verify the listed files before continuing.')
    print('PASS:', len(actual.splitlines()), 'files')
