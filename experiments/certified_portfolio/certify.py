"""Rebuild literal Lean inputs from frozen public data and kernel-check finite claims."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

from study import HERE, read, size, render, check_manifest, digest
from tasks import ROLES, validate
from packing import ARMS
from search import MODES, LIMITS

ALLOWED = {'propext','Quot.sound','Classical.choice'}


def nat(x):
    if type(x) is not int or not 0 <= x < 10000:
        raise ValueError('Expected bounded natural number')
    return str(x)


def seq(items, fn=nat):
    return '[' + ','.join(map(fn,items)) + ']'


def task_expr(task):
    s = task['spec']
    match task['family']:
        case 'pack':
            return f".pack {seq(s['weights'])} {nat(s['bins'])} {nat(s['capacity'])}"
        case 'independent':
            edges = seq(s['edges'],lambda e:f'({nat(e[0])},{nat(e[1])})')
            return f".independent {nat(s['n'])} {nat(s['count'])} {edges}"
        case 'exact':
            return f".exact {nat(s['n'])} {nat(s['count'])} {seq(s['sets'],seq)}"
        case _:
            raise ValueError('Unknown problem')


def delivery(task, *rows):
    if any(r['name']!=task['name'] or r.get('solved',int(r['witness'] is not None)) !=
           int(r['witness'] is not None) for r in rows):
        raise ValueError('Misaligned delivered witness')
    return '('+task_expr(task)+','+seq(rows,lambda row:
        'none' if row['witness'] is None else 'some '+seq(row['witness']))+')'


def emit():
    data = read('test')
    cloud = []
    for task,rows in data:
        pairs = []
        for role in ROLES:
            if role in rows:
                a = rows[role]['answer']
                pairs.append(f"({seq(a)},{str(validate(task,a)=='pass').lower()})")
        cloud.append(f"({task_expr(task)},{seq(pairs,str)},{str(size(task)<=9).lower()})")
    search = json.loads((HERE/'search_results.json').read_text())
    pack = json.loads((HERE/'packing_results.json').read_text())
    lines = ['import Witness\nimport Replay','namespace Frozen','open Witness','set_option maxHeartbeats 6000000',
             'set_option maxRecDepth 8192']
    def literal(name, type_, rows):
        lines.append('def '+name+' : List '+type_+' := [\n  '+',\n  '.join(rows)+'\n]')
    literal('cloud','Trace',cloud)
    lines += ['theorem cloud_verdicts : cloud.length = 72 ∧ cloudChecks cloud = true ∧',
              '    (cloud.map (fun x => x.2.1.length)).sum = 423 ∧',
              '    cloudTotals cloud = [9,12,12,11,12,12] := by decide +kernel']
    def table(name, rows, counts, n, extra=''):
        literal(name,'Delivery',rows)
        w = len(counts)
        lines.append(f'theorem {name}_verified : {name}.length = {n} ∧ '
                     f'validTable {w} {name} = true ∧\n'
                     f'    totals {w} {name} = {seq(counts)}{extra} := by decide +kernel')
    for cap in LIMITS:
        arm = search['outcomes'][str(cap)]
        rows = [delivery(t,*(arm[m][i] for m in MODES)) for i,(t,_) in enumerate(data)]
        counts = [search['totals'][str(cap)][m]['solved'] for m in MODES]
        table('probes'+str(cap),rows,counts,72)
    table('full',[delivery(t,search['full'][i]) for i,(t,_) in enumerate(data)],[72],72)
    for name,n,counts in [('new',120,[33,105,43,106]),('posthoc',24,[11,19,14,21])]:
        test = pack[name]
        rows = [delivery(t,*(test['outcomes'][m][i] for m in ARMS))
                for i,t in enumerate(test['inputs'])]
        extra = ' ∧\n    discordant true fresh = 77 ∧ discordant false fresh = 4' if name=='new' else ''
        table('fresh' if name=='new' else name,rows,counts,n,extra)
    lines += ['theorem pool_coverage : oracle cloud = 13 := by decide +kernel',
              'def reproducible (row : Delivery) : Bool :=',
              '  match row.1 with',
              '  | .pack weights bins cap => Replay.compare weights bins cap row.2',
              '  | _ => false',
              'theorem fresh_replayed : fresh.all reproducible = true := by decide +kernel',
              'theorem posthoc_replayed : posthoc.all reproducible = true := by decide +kernel',
              'end Frozen']

    return '\n\n'.join(lines)+'\n'


def prove():
    for path in ('plan','data','locked','extension','packing'):
        check_manifest(path+'.sha256')
    tool = (HERE/'lean-toolchain').read_text().strip()
    if tool != 'leanprover/lean4:v4.33.1':
        raise ValueError('Unrecognized toolchain')
    version = subprocess.check_output(['lean','--version'],cwd=HERE,text=True)
    if 'version 4.33.1,' not in version:
        raise ValueError('Toolchain drift')
    emitted = emit()
    if (HERE/'Frozen.lean').read_text()!=emitted:
        raise ValueError('Frozen theorem inputs changed')
    sources = []
    names = []
    for module in ('Portfolio','Witness','Replay','Frozen'):
        source = (HERE/(module+'.lean')).read_text()
        if re.search(r'\b(sorry|axiom|admit|native_decide|unsafe|implemented_by)\b',source):
            raise ValueError('Unexpected proof escape')
        names.extend(module+'.'+n for n in re.findall(r'^theorem (\w+)',source,re.M))
        sources.append(source.removeprefix('import Std\n').removeprefix('import Witness\nimport Replay\n'))
    if len(set(names)) != len(names):
        raise ValueError('Duplicate theorem name')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'Audit.lean'
        path.write_text('import Std\n'+'\n'.join(sources)+'\n'+
                        '\n'.join('#print axioms '+n for n in names)+'\n')
        p = subprocess.run(['lean','-DwarningAsError=true',str(path)],cwd=HERE,
                           capture_output=True,text=True,timeout=180)
        if p.returncode:
            raise ValueError((p.stdout+p.stderr)[:2000])
    dep = {}
    for n in names:
        matches = re.findall("^'"+re.escape(n)+r"' (does not depend on any axioms|depends on axioms: \[[^]]*])$",p.stdout,re.M)
        if len(matches)!=1:
            raise ValueError('Missing proof report '+n)
        used = [] if '[' not in matches[0] else sorted(x.strip() for x in matches[0].split('[')[1][:-1].split(','))
        if not set(used) <= ALLOWED:
            raise ValueError('Unapproved axiom')
        dep[n] = used
    return dict(toolchain=tool,dependencies=dep,sha256={p.name:digest(p) for p in HERE.glob('*.lean')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build',action='store_true')
    args = parser.parse_args()
    if args.build:
        with (HERE/'Frozen.lean').open('x') as out:
            out.write(emit())
    report = prove()
    path = HERE/'proofs.json'
    if args.build:
        with path.open('x') as out:
            out.write(render(report))
    elif render(report)!=path.read_text():
        raise ValueError('Proof inventory changed')
    print(len(report['dependencies']), 'theorems checked. All dependencies within allowlist.')
