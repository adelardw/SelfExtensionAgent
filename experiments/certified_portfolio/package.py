"""Build a standalone supplement, with no checkout metadata or raw run directories."""
import argparse
import hashlib
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
FILES = """README.md protocol.md extension.md packing_protocol.md collect.py tasks.py study.py
search.py packing.py certify.py audit.py package.py plan.sha256 locked.sha256 data.sha256
extension.sha256 packing.sha256 dev.jsonl test.jsonl choice.json results.json search_results.json
packing_results.json Witness.lean Replay.lean Portfolio.lean Frozen.lean lean-toolchain proofs.json
paper.tex paper.pdf""".split()


def inputs():
    files = {}
    paths = [HERE/name for name in FILES] + [PROJECT/'src/coding'/name
                                            for name in ('portfolio.py','probe_search.py')]
    for path in paths:
        if path.is_symlink() or path.resolve()!=path:
            raise ValueError('Refuse linked inputs')
        name = path.relative_to(PROJECT).as_posix()
        data = path.read_bytes()
        if path.suffix!='.pdf' and path.name!='package.py' and any(v in data for v in (b'/Users/',b'/private/tmp/',b'sk-or-v1-')):
            raise ValueError('Review supplement metadata')
        files[name] = data
    files['SHA256SUMS'] = ''.join(
        f'{hashlib.sha256(data).hexdigest()}  {name}\n' for name,data in files.items()).encode()
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    files=inputs()
    archive=HERE/'supplement.zip'
    if archive.is_symlink():
        raise ValueError('Unexpected symlink')
    if not args.check:
        with zipfile.ZipFile(archive,'x') as out:
            for name,data in files.items():
                entry=zipfile.ZipInfo(name)
                entry.create_system=3
                entry.external_attr=0o100644 << 16
                out.writestr(entry,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    with zipfile.ZipFile(archive) as check:
        if check.namelist()!=list(files) or check.comment or any(
                check.read(name)!=data for name,data in files.items()):
            raise ValueError('Archive differs from expected contents')
    print(hashlib.sha256(archive.read_bytes()).hexdigest(), archive.name)


if __name__ == '__main__':
    main()
