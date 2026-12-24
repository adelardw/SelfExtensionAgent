"""Small, query-directed packets. No agent transcripts, proof bodies or new authority."""
from __future__ import annotations

import ast
import re

from .coordination import terms


def excerpt(text, limit):
    """Truncate on UTF-8 and line boundaries, retaining an explicit marker."""
    data = text.encode()
    if len(data) <= limit:
        return text
    marker = '\n[excerpt]'
    if limit <= len(marker):
        return ''
    head = data[:limit-len(marker)].decode(errors='ignore')
    return (head.rsplit('\n', 1)[0] if '\n' in head else head) + marker


_DECL = re.compile(r'^(?:@\[[^\n]*?\]\s*)?(?:private |noncomputable )?'
                   r'(theorem|lemma|def|abbrev|variable|inductive|structure)\b[^\n]*', re.MULTILINE)


def signatures(text, task, limit=2800):
    """Extract Lean declarations for retrieval only. Lean remains the verifier."""
    matches = list(_DECL.finditer(text))
    tokens = terms(task) - {'theorem','by','type','def','prop','nat','true','false','list','bool'}
    rows = []
    for i, match in enumerate(matches):
        kind = match[1]
        chunk = text[match.start():matches[i+1].start() if i+1 < len(matches) else None]
        chunk = chunk.split('\n\n',1)[0].split('\n--',1)[0]
        if kind in {'lemma','theorem'}:
            chunk = chunk.split(':=',1)[0]
        chunk = chunk.strip()
        hits = tokens & terms(chunk)
        score = sum(3 if len(t) > 2 else .25 for t in hits)
        if kind == 'variable':
            score = 100
        elif kind in {'def','abbrev','inductive','structure'} and len(match[0].split()) > 1:
            if match[0].split()[1].casefold() in tokens:
                score += 12
        elif kind in {'lemma','theorem'} and chunk.splitlines()[0] in task:
            continue
        if score > 0 and len(chunk.encode()) <= 900:
            rows.append((score, i, chunk))
    chosen = []
    for _, i, chunk in sorted(rows, key=lambda x: (-x[0], x[1])):
        size = len(chunk.encode()) + 1
        if size <= limit:
            chosen.append((i, chunk))
            limit -= size
    return '\n'.join(c for _, c in sorted(chosen))


def api_excerpt(text, task, draft, limit=1700):
    """Rank public Python interfaces without importing or executing a package."""
    if len(text.encode()) > 160000:
        return ''
    try:
        tree = ast.parse(text)
    except (ValueError, SyntaxError, RecursionError):
        return ''
    query = terms(task.replace('_', ' '))
    used = terms(draft)
    lines = text.splitlines()
    choices = []
    def collect(nodes, owner=''):
        for node in nodes:
            if isinstance(node, ast.ClassDef) and not owner:
                collect(node.body, node.name)
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or node.name.startswith('_'):
                continue
            name = node.name.lower()
            doc = ast.get_docstring(node) or ''
            hits = query & terms((node.name+' '+doc[:350]).replace('_', ' '))
            score = 4 * (name in used) + 3 * (owner.lower() in query) + sum(len(t)>3 for t in hits)
            if not score:
                continue
            line = lines[node.lineno-1].strip()
            if not line.endswith(':'):
                line = 'def '+node.name+'(...)'
            row = (owner+'.' if owner else '')+line.removeprefix('def ')
            if doc:
                row += ' — '+doc.splitlines()[0][:108]
            choices.append((-score, node.lineno, row))
    collect(tree.body)
    return excerpt('\n'.join(r for _,_,r in sorted(choices)[:14]), limit)


def strategy(family, role):
    """Diverse plans for small models. No project names or expected outputs."""
    advice = {
        'proof': {
            'reason': 'Match the goal backwards against library lemma conclusions. Compose existing lemmas. '
                      'Use apply, exact or refine, and check the order of explicit arguments and implicit variables.',
            'implement': 'Use a short Lean proof. Try the built-in grind, simp_all or solve_by_elim tactics '
                         'with the most relevant local lemmas. The theorem parameters are already in scope.',
            'repair': 'Check the exact current goal after each step. Unfold relevant definitions first. '
                      'Destructure hypotheses before constructing witnesses. Never introduce existing binders again.',
        },
        'prediction': {
            'reason': 'Audit array shapes and label semantics. Map class values to dense internal indices. '
                      'Invert that mapping on return. Check held-out generalization and output order.',
            'implement': 'Choose a simple vectorized estimator complying with the requested method. '
                         'Use stable numerics, training-only scaling where appropriate and robust initialization.',
            'repair': 'Near-zero accuracy may be an output contract bug. Check encoding, missing data, '
                      'normalization, convergence and output order before tuning.',
        },
        'general': {
            'reason': 'Use documented standard-library operations for existing formats. '
                      'Avoid manual parsing, encoding and reconstruction where possible. Preserve untouched fields.',
            'implement': 'Prefer a small explicit algorithm. Trace repeated, absent and malformed values, '
                         'whitespace, precision and non-ASCII inputs. Enforce the full contract.',
            'repair': 'Minimize changes while checking every boundary and invalid-input requirement.',
        },
    }
    return advice.get(family, {}).get(role, '')


def caller_context(text, reference, target, limit=900):
    """Recover a direct delegating API from an explicitly read Python module.

    Only emit names, argument bindings, simple type names and attributes.
    No statements, defaults, test data, arbitrary annotations or class bodies.
    """
    from pathlib import PurePosixPath

    ref, path = PurePosixPath(reference), PurePosixPath(target)
    if (
        path.suffix != ".py"
        or ref.suffix != ".py"
        or ref == path
        or len(text.encode()) > 160000
        or ".." in path.parts + ref.parts
        or not all(p.isidentifier() for p in path.with_suffix("").parts)
    ):
        return ""
    try:
        tree = ast.parse(text)
    except (ValueError, SyntaxError, RecursionError):
        return ""

    def bindings(nodes):
        for imp in nodes:
            if not isinstance(imp, ast.ImportFrom) or imp.level > 1:
                continue
            parts = (ref.parent.parts if imp.level else ()) + tuple(
                (imp.module or "").split(".")
            )
            if parts == path.with_suffix("").parts:
                for alias in imp.names:
                    yield alias.asname or alias.name, alias.name

    def types(node, depth=0):
        if depth > 5:
            return ""
        if isinstance(node, ast.Name):
            return node.id
        if isinstance(node, ast.Attribute):
            return node.attr
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return "|".join(
                filter(
                    None, (types(node.left, depth + 1), types(node.right, depth + 1))
                )
            )
        if isinstance(node, ast.Subscript):
            return types(node.value, depth + 1)
        return ""

    rows = []
    top = list(bindings(tree.body))
    for owner in [None, *(n for n in tree.body if isinstance(n, ast.ClassDef))]:
        for fn in (owner or tree).body:
            if not isinstance(fn, ast.FunctionDef) or not fn.body:
                continue
            end = fn.body[-1]
            call = end.value if isinstance(end, ast.Return) else None
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                continue
            found = [
                name
                for alias, name in [*top, *bindings(fn.body)]
                if alias == call.func.id
            ]
            if len(found) != 1 or call.keywords or not 1 <= len(call.args) <= 12:
                continue
            if any(
                not isinstance(n, (ast.ImportFrom, ast.Import, ast.Pass))
                and not (
                    isinstance(n, ast.Expr)
                    and isinstance(n.value, ast.Constant)
                    and isinstance(n.value.value, str)
                )
                for n in fn.body[:-1]
            ):
                continue
            params = {
                a.arg: types(a.annotation)
                for a in [*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs]
            }
            if fn.args.kwarg:
                params[fn.args.kwarg.arg] = "dict"
            if owner and "self" in params:
                params["self"] = owner.name
            if call.func.id in params or not all(
                isinstance(a, ast.Name) and a.id in params for a in call.args
            ):
                continue
            caller = (owner.name + "." if owner else "") + fn.name
            args = ", ".join(
                a.id + (": " + params[a.id] if params[a.id] else "") for a in call.args
            )
            row = f"{caller} returns {found[0]}({args}) -> {types(fn.returns) or '?'}"
            if owner:
                fields = sorted(
                    {
                        n.attr
                        for n in ast.walk(owner)
                        if isinstance(n, ast.Attribute)
                        and isinstance(n.value, ast.Name)
                        and n.value.id == "self"
                        and not n.attr.startswith("__")
                    }
                )
                bases = [types(b) for b in owner.bases if types(b)]
                if bases:
                    row += " bases=" + ",".join(bases)
                if fields:
                    row += " members=" + ",".join(fields[:20])
                methods = [
                    n.name
                    for n in owner.body
                    if isinstance(n, ast.FunctionDef)
                    and n is not fn
                    and not n.name.startswith("_")
                ]
                if methods:
                    row += " related=" + ",".join(methods[:16])
            # Only names. No implementation, literal argument or free-form docstring.
            imports = [
                "." * n.level + (n.module or "") + "." + a.name
                for n in tree.body
                if isinstance(n, ast.ImportFrom)
                and n.module not in ("__future__", "typing", "collections.abc")
                for a in n.names
                if a.name != "*" and a.name != found[0]
            ]
            if imports:
                row += " module imports=" + ",".join(imports[:10])
            if len(row.encode()) <= limit:
                rows.append(row)
                limit -= len(row.encode()) + 1
            if len(rows) == 3:
                return "\n".join(rows)
    return "\n".join(rows)
