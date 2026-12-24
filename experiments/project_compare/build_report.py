"""Build the offline viewer from recorded data only. No execution of generated code."""
import json

from .audit_all import STUDIES
from .projects import BASE, CASES, digest
from .run import ARMS
from .tables import load


def read(path):
    return json.loads(path.read_text())


def payload():
    probes = {(p['series'], p['file']): p for p in read(BASE/'stress.json')}
    data = {}
    for series, (folder, _) in STUDIES.items():
        report = read(folder/'report.json')
        rows = []
        for row, v in zip(load(folder), report['verdicts'], strict=True):
            f = f"{row['rep']}-{row['case']}-{row['arm']}.json"
            run = read(folder/'runs'/f)
            probe = probes.get((series, f))
            assert digest(run['answer'].encode()) == row['sha256']
            if probe:
                assert probe['sha256'] == row['sha256'] and v['accepted']
            rows.append(dict(row, scores=v['scores'], axioms=v['axioms'], probe=probe,
                             **{k: run[k] for k in ('answer', 'trace', 'actors', 'status', 'stop', 'admitted')}))
        assert len(rows) == len(CASES)*len(ARMS)*2
        data[series] = dict(rows=rows, summary=report['summary'])
    return dict(series=data, cases=CASES, arms=ARMS, projects=read(BASE/'manifest.json')['projects'])


def render():
    template = (BASE/'viewer.html.in').read_text()
    encoded = json.dumps(payload(), ensure_ascii=False, separators=(',', ':')).replace('<', '\\u003c')
    assert template.count('@@STUDY@@') == 1
    return template.replace('@@STUDY@@', encoded)


if __name__ == '__main__':
    (BASE/'report.html').write_text(render())
