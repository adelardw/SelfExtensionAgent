"""Post-hoc specification probes. Never overwrite the frozen verdicts or submissions."""
import asyncio
import json
from pathlib import Path
import sys
import tempfile

from .audit_all import STUDIES
from .evaluate import execute, validate
from .projects import BASE, build, digest

# These cases were written after inspecting submissions. They cannot be primary endpoints.
PROBES = {
    'httpx': ('past_by_half_second', """
near = t.replace(microsecond=500000)
header = {'Retry-After':'Mon, 01 Jan 2024 00:00:00 GMT'}
value = retry_delay(httpx.Response(503,headers=header),near,60)
assert value == 0, value
"""),
    'starlette': ('duplicate_blank_and_escaped_key', """
from urllib.parse import parse_qsl
u = URL('/r?b=1&a+b=%2B&b=&c#r')
v = patch(u, {'a b':['','+', 'x/y'], 'c':None})
assert parse_qsl(v.query, keep_blank_values=True) == [
    ('b','1'),('b',''),('a b',''),('a b','+'),('a b','x/y')]
assert v.fragment == 'r'
"""),
    'click': ('mixed_fields', """
assert d.convert(' 01h02m03s ',None,None) == 3723
"""),
    'iris': ('negative_label_codes', """
new_pred = np.asarray(predict(args[0],args[1]-100,args[2]))
assert np.array_equal(new_pred, pred-100)
"""),
    'wine': ('negative_label_codes', """
new_pred = np.asarray(predict(args[0],args[1]-100,args[2]))
assert np.array_equal(new_pred, pred-100)
"""),
    'karate': ('negative_label_codes', """
new_labels = np.where(args[1] == -1,-1,args[1]-100)
new_pred = np.asarray(predict(args[0],new_labels))
assert np.array_equal(new_pred, pred-100)
""")
}

async def probe(folder, data, verdict):
    case = verdict['case']
    file = f"{verdict['rep']}-{case}-{verdict['arm']}.json"
    run = json.loads((folder/'runs'/file).read_text())
    source = run['answer']
    assert digest(source.encode()) == run['sha256'] == verdict['sha256']
    label, extra = PROBES[case]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        project = build(root, case, data)
        if validate(project, source):
            raise ValueError('Unexpected validation failure')
        (root/project.target).write_text(source)
        result = await execute(project, root, (root/'public.py').read_text() + extra)
        failure = result['output'].splitlines()[-1][:120] if not result['ok'] else ''
        if failure and not failure.startswith(('AssertionError', 'IndexError', 'ValueError')):
            raise ValueError('Inspect unexpected sandbox error before recording')
        return dict(file=file, sha256=run['sha256'], probe=label, passed=result['ok'], failure=failure)

async def main(data):
    rows = []
    for series, (folder, _) in STUDIES.items():
        verdicts = json.loads((folder/'report.json').read_text())['verdicts']
        for v in verdicts:
            if v['accepted'] and v['case'] in PROBES:
                row = await probe(folder, data, v)
                print(series, row['file'], row['passed'], row['failure'])
                rows.append(dict(series=series, **row))
    path = BASE/'stress.json'
    payload = (json.dumps(rows, indent=2)+'\n').encode()
    if path.exists():
        assert path.read_bytes() == payload
    else:
        with path.open('xb') as f:
            f.write(payload)

if __name__ == '__main__':
    asyncio.run(main(Path(sys.argv[1])))
