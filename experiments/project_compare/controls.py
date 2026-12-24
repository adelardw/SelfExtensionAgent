"""Test the loaders, compiler, sandbox and failure modes without solving any tasks."""
import asyncio
import sys
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from .projects import BASE, CASES, PROOFS, SWE, ML, HEADER, VERSIONS, build, dataset, SEEDS
from .evaluate import EXTRA, grade, execute, validate
from importlib.metadata import version
from src.coding.lean import verify
from src.coding.harness import Workspace

async def check(folder):
    assert all(version(k)==v for k,v in VERSIONS.items())
    for name in CASES:
        with TemporaryDirectory() as td:
            root=Path(td)
            p=build(root,name,folder)
            assert not (root/p.target).exists() and (root/p.reference).is_file()
            if name in PROOFS:
                ws=Workspace(root,root/'.sea'/'check',{})
                ws.directory.mkdir(parents=True)
                ws.path('Control.lean').write_text(ws.path('Library.lean').read_text()+
                    '\ntheorem controlGoal (n : Nat) : n = n := by rfl\n')
                result=await verify(ws,'lean:Control.lean#controlGoal')
                ws._scratch.cleanup()
                assert result['ok'],result['output'][-450:]
                assert validate(p,'  sorry') and validate(p,'  rfl\naxiom bad : False')
                bad=await grade(name,'  skip',folder)
                assert not bad['ok'] and 'unsolved goals' in bad['output'], bad['output'][-500:]
            else:
                script=HEADER
                if name in SWE:
                    compile(SWE[name][1]+EXTRA[name],'<tests>','exec')
                    script+=f"import {name}\nassert {name}.__file__.startswith(os.getcwd()+'/')\n"
                else:
                    for seed in SEEDS:
                        inputs,labels=dataset(folder,name,seed)
                        assert len(set(labels))>1 and len(labels)>15
                    script+="import numpy as np\nassert np.load('features.npz').files\n"
                control=await execute(p,root,script)
                assert control['ok'],control['output'][-400:]
                assert not (await grade(name,'raise ValueError()',folder))['ok']
                assert not (await grade(name,'',folder))['ok']
            print(name,'ok',flush=True)

if __name__=='__main__':
    asyncio.run(check(Path(sys.argv[1])))
