"""Build the offline supplement from an explicit allowlist with fixed ZIP metadata."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parent
FILES = ('REPRODUCE.md', 'events.json', 'paired.json', 'replay.py', 'results.json', 'verify.py')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='Compare existing package without rewriting')
    args = parser.parse_args()
    files = {}
    for name in FILES:
        path = ROOT / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f'Expected a regular file for {name}')
        files[name] = path.read_bytes()
    subprocess.run([sys.executable, '-S', '-B', str(ROOT/'replay.py'), '--check'], check=True)
    files['SHA256SUMS'] = ''.join(
        f'{hashlib.sha256(content).hexdigest()}  {name}\n' for name, content in files.items()
    ).encode()
    archive = ROOT / 'replay.zip'
    if archive.is_symlink():
        raise ValueError('Refuse symlink')
    if not args.check:
        with zipfile.ZipFile(archive, 'x') as out:
            for name, content in files.items():
                entry = zipfile.ZipInfo(name)
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                out.writestr(entry, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    with zipfile.ZipFile(archive) as check:
        if (check.namelist() != list(files) or check.comment or
                any(check.read(name) != content for name, content in files.items())):
            raise ValueError('Package differs from checked files')
    print(hashlib.sha256(archive.read_bytes()).hexdigest(), archive.name)


if __name__ == '__main__':
    main()
