"""Reproduce the frozen experiment and run independent rejection controls offline."""
import hashlib
from pathlib import Path
import subprocess
import tempfile

from study import HERE, check_manifest, read, select, evaluate, render
from tasks import compact, prompt
from certify import prove, nat
from search import evaluate_search
from packing import run as packing_run


def check_request(task, role, row, root):
    key = hashlib.sha256((task['name']+'/'+role).encode()).hexdigest()
    body = dict(model='qwen/qwen3.5-9b',
                messages=[dict(role='user',content=prompt(task,role,root))],
                seed=int(key[:7],16),max_tokens=96,temperature=0.65,
                reasoning={'enabled':False,'exclude':True},
                provider={'only':['primeintellect/bf16'],'allow_fallbacks':False,
                          'max_price':{'prompt':0.1,'completion':0.15,'request':0}})
    if hashlib.sha256(compact(body).encode()).hexdigest()!=row['request']:
        raise ValueError('Mismatched request digest')


def negative_controls():
    try:
        nat(True)
    except ValueError:
        pass
    else:
        raise ValueError('Boolean accepted as an integer')
    # Both false claims must be rejected. Check diagnostics so an import or syntax
    # failure cannot masquerade as the expected negative result.
    cases = [
      ('Witness.lean','Witness.feasible [0,0] (.pack [4,5] 2 6) = true'),
      ('Replay.lean', 'Replay.solve [4,5] 2 6 true true = none'),
      ('Witness.lean','Witness.feasible [0,1] (.independent 3 2 [(0,1)]) = true'),
      ('Witness.lean','Witness.feasible [0,0] (.exact 2 2 [[0],[1]]) = true'),
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'Negative.lean'
        for file, statement in cases:
            path.write_text((HERE/file).read_text()+'\nexample : '+statement+' := by decide +kernel\n')
            p = subprocess.run(['lean','-DwarningAsError=true',str(path)],cwd=HERE,text=True,
                               capture_output=True,timeout=20)
            diagnostic = p.stdout+p.stderr
            if (p.returncode==0 or 'proved that the proposition' not in diagnostic or 'is false' not in diagnostic):
                raise ValueError('Unexpected negative control '+diagnostic[:600])


def main():
    for name in ('plan','data','locked','extension','packing'):
        check_manifest(name+'.sha256')
    dev,test = read('dev'), read('test')
    for split in (dev,test):
        for task,rows in split:
            for role,row in rows.items():
                check_request(task,role,row,rows['root']['answer'])
    selection = select(dev)
    scores = evaluate(test,selection)
    search = evaluate_search(test)
    packing = packing_run()
    for name, result in [('choice',selection),('results',scores),('search_results',search),
                         ('packing_results',packing)]:
        if (HERE/(name+'.json')).read_text()!=render(result):
            raise ValueError(f'Export differs from replay: {name}')
    if selection['selected'] != (('repeat2','repeat1'),('repeat1','repeat2')):
        raise ValueError('Certificate uses another schedule')
    tables = scores['totals']
    if [tables[k]['solved'] for k in ('root','repeat','fixed','repair','best_fixed','selected')] != [9,12,12,11,12,12]:
        raise ValueError('Python/Lean counts differ')
    if selection['best_fixed'] != (('repeat2','repeat1'),)*2:
        raise ValueError('Best-fixed route drift')
    print('Checked 567 request digests, all task grids, selection, costs and outcomes.',flush=True)
    proofs = prove()
    if render(proofs)!=(HERE/'proofs.json').read_text():
        raise ValueError('Proof report drift')
    negative_controls()
    print(len(proofs['dependencies']), 'Lean theorems checked. Four false Lean claims rejected.')


if __name__ == '__main__':
    main()
