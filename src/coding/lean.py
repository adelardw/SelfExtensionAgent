"""Lean obligations for local source snapshots. No package or toolchain downloads."""
from __future__ import annotations

import re
import shutil
import tomllib
from pathlib import Path

PREFIX = 'lean:'
STANDARD_AXIOMS = {'propext', 'Classical.choice', 'Quot.sound'}


def target(label):
    path, sep, theorem = label.removeprefix(PREFIX).partition('#')
    if (not path.endswith('.lean') or Path(path).is_absolute() or '..' in Path(path).parts
            or '\n' in path or '\x00' in path or (sep and not re.fullmatch(r"[^\W\d][\w']*(?:\.[^\W\d][\w']*)*", theorem))):
        raise ValueError('Expected lean:relative/file.lean or lean:relative/file.lean#Namespace.theorem')
    return path, theorem


def register(ws, labels=()):
    """Reconstruct trusted argv, including after resume and merging proposals."""
    if 'probe' not in ws.verifier_tools:
        return set()
    required = {name for name in labels if name.startswith(PREFIX)}
    covered = {target(label)[0] for label in required}
    required.update(PREFIX + path for path in ws.changed if path.endswith('.lean') and path not in covered)
    for name in required:
        path, _ = target(name)
        ws.path(path)
        via_lake = any(ws.path(f).is_file() for f in ('lakefile.lean','lakefile.toml'))
        flags = ['-DwarningAsError=true']
        ws.checks[name] = (['lake','lean','./'+path,'--',*flags] if via_lake
                           else ['lean',*flags,'./'+path])
    return required


def installed_runtime(root):
    """Only a concrete official version already installed by the operator."""
    pin = root/'lean-toolchain'
    home = Path.home()/'.elan'
    if pin.exists():
        if pin.is_symlink() or pin.stat().st_size > 256:
            raise ValueError('Invalid Lean toolchain pin')
        version = pin.read_text().strip()
    elif (home/'settings.toml').is_file():
        with (home/'settings.toml').open('rb') as f:
            version = tomllib.load(f).get('default_toolchain','')
    else:
        return None
    if not re.fullmatch(r'leanprover/lean4:v\d+\.\d+\.\d+(?:-rc\d+)?', version):
        raise ValueError('Lean needs an installed, pinned leanprover/lean4:vX.Y.Z toolchain')
    base = home/'toolchains'/version.replace('/','--').replace(':','---')
    if base.resolve() != base or not (base/'bin/lean').is_file():
        raise ValueError('Pinned Lean toolchain is unavailable offline')
    return base


def check_dependencies(output, theorem):
    found = re.findall(r"^'" + re.escape(theorem) +
                       r"' (does not depend on any axioms|depends on axioms: \[[^]]*])\s*$", output, re.M)
    if not found or len(set(found)) != 1:
        raise ValueError('Missing or inconsistent #print axioms report for '+theorem)
    if '[' not in found[0]:
        return []
    axioms = {s.strip() for s in found[0].split('[',1)[1][:-1].split(',')}
    if axioms - STANDARD_AXIOMS:
        raise ValueError('Unapproved axiom dependencies: '+', '.join(sorted(axioms - STANDARD_AXIOMS)))
    return sorted(axioms)


async def verify(staging, label):
    path, theorem = target(label)
    try:
        # A check may only augment the disposable copy, never the source tree.
        source = staging.path(path)
        if not source.is_file():
            raise ValueError('Missing Lean source: '+path)
        runtime = installed_runtime(staging.root)
        register(staging, [label])
        argv = list(staging.checks[label])
        if runtime:
            argv[0] = str(runtime/'bin'/argv[0])
        elif not shutil.which(argv[0]):
            raise ValueError('Lean checker unavailable offline')
        if theorem:
            with source.open('a') as f:
                f.write('\n#print axioms '+theorem+'\n')
        result = await staging.command(argv, lean_runtime=runtime)
        result['command'] = ' '.join(staging.checks[label])
        if result['ok'] and theorem:
            result['axioms'] = check_dependencies(result['output'], theorem)
            result['declaration'] = theorem
        return result
    except (OSError, ValueError) as exc:
        return {'ok':False,'output':str(exc)}
